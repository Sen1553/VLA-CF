"""Frozen, instruction-conditioned pi0.5 prefix features (no action sampling).

OpenPI/JAX dependencies are imported only when constructing Pi05Encoder. The
NumPy helpers remain usable for checking the input and pooling contracts.
"""

import copy
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path
import types

import numpy as np


PATCH_GRID = 16
CAMERA_ORDER = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _checkpoint_signature(checkpoint_dir):
    """Read-only inventory of weight and normalization files, relative to root."""
    root = Path(checkpoint_dir)
    signature = {}
    for subtree in ("params", "assets"):
        directory = root / subtree
        if not directory.is_dir():
            raise ValueError("JAX checkpoint must contain a {} directory".format(subtree))
        files = sorted((path for path in directory.rglob("*") if path.is_file()),
                       key=lambda path: path.relative_to(root).as_posix())
        if not files:
            raise ValueError("Checkpoint {} directory contains no files".format(subtree))
        for path in files:
            stat = path.stat()
            signature[path.relative_to(root).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return dict(sorted(signature.items()))


def _assert_checkpoint_unchanged(checkpoint_dir, signature):
    try:
        current = _checkpoint_signature(checkpoint_dir)
    except (OSError, ValueError) as exc:
        raise ValueError("Checkpoint changed during fingerprinting or model loading") from exc
    if current != signature:
        raise ValueError("Checkpoint changed during fingerprinting or model loading")


def _update_file_hash(digest, path):
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)


def fingerprint_checkpoint(checkpoint_dir, *, expected_signature=None, announce=False):
    """Hash sorted relative names, byte sizes and contents under params/assets.

    The digest does not depend on the absolute directory or modification times.
    Size/mtime inventories guard against changes during the read, but are not
    part of the portable content identity. No files are written to the checkpoint.
    """
    root = Path(checkpoint_dir)
    signature = _checkpoint_signature(root)
    if expected_signature is not None and signature != expected_signature:
        raise ValueError("Checkpoint changed before fingerprinting")
    total_bytes = sum(item[0] for item in signature.values())
    if announce and total_bytes >= 64 * 1024 * 1024:
        print("Fingerprinting checkpoint weights and normalization: {} files, {:.2f} GiB (read-only SHA-256)".format(
            len(signature), total_bytes / (1024 ** 3)), flush=True)
    digest = hashlib.sha256(b"pi05-params-assets-v1\0")
    for relative, (size, _) in signature.items():
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(size.to_bytes(8, "big"))
        _update_file_hash(digest, root / relative)
    _assert_checkpoint_unchanged(root, signature)
    return digest.hexdigest()


def _source_fingerprints(modules):
    """Stable module names plus source content, without machine-specific paths."""
    hashes = {}
    for module in modules:
        path = Path(module.__file__)
        if path.suffix != ".py":
            source = inspect.getsourcefile(module)
            if source is None:
                raise ValueError("Python source unavailable for {}".format(module.__name__))
            path = Path(source)
        before = path.stat()
        digest = hashlib.sha256()
        _update_file_hash(digest, path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Model source changed while fingerprinting {}".format(module.__name__))
        hashes[module.__name__] = digest.hexdigest()
    return dict(sorted(hashes.items()))


def _check_grid(pool_grid, patch_grid=PATCH_GRID):
    if (isinstance(pool_grid, bool) or not isinstance(pool_grid, int)
            or pool_grid < 1 or patch_grid % pool_grid):
        raise ValueError("pool_grid must be a positive integer divisor of the 16-patch grid")


def prepare_request(inputs):
    """Whitelist current observations and the scoring prompt, without flipping.

    In particular, a caller may supply actions and labels in the same mapping:
    none of them is forwarded to the frozen backbone's input transforms.
    """
    request = {}
    for source, destination in (("image", "observation/image"),
                                ("wrist_image", "observation/wrist_image")):
        array = np.asarray(inputs[source])
        if array.ndim != 3 or array.shape[-1] != 3 or min(array.shape[:2]) < 1 or array.dtype != np.uint8:
            raise ValueError("{} must be a recorded HWC uint8 RGB image".format(source))
        request[destination] = array.copy()
    state = np.asarray(inputs["state"])
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("state must be a finite vector of shape (8,)")
    prompt = inputs["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty scoring instruction")
    request["observation/state"] = state.copy()
    request["prompt"] = prompt
    return request


def _pool_prefix_impl(hidden, mask, camera_count, pool_grid, patch_grid, xp):
    """Shared NumPy/JAX implementation; shape decisions are static under JIT."""
    visual_length = camera_count * patch_grid * patch_grid
    width = hidden.shape[-1]
    cell = patch_grid // pool_grid
    visual = hidden[:visual_length].reshape(camera_count, pool_grid, cell, pool_grid, cell, width)
    valid = mask[:visual_length].reshape(camera_count, pool_grid, cell, pool_grid, cell)
    counts = valid.astype(xp.float32).sum(axis=(2, 4))
    visual = xp.where(valid[..., None], visual, 0.0).sum(axis=(2, 4)) / xp.maximum(counts[..., None], 1.0)
    language_valid = mask[visual_length:]
    language = xp.where(language_valid[:, None], hidden[visual_length:], 0.0).sum(axis=0)
    language = language / xp.maximum(language_valid.astype(xp.float32).sum(), 1.0)
    context = xp.concatenate([visual.reshape(-1, width), language[None]], axis=0)
    context_mask = xp.concatenate([(counts > 0).reshape(-1), language_valid.any()[None]], axis=0)
    return context.astype(xp.float32), context_mask


def pool_prefix_tokens(prefix_output, prefix_mask, *, camera_count=3, pool_grid=8):
    """Pool final prefix hidden states: each 16x16 camera -> grid, text -> 1.

    Invalid camera tokens remain present with false masks and zero features.
    Padding text tokens are excluded from the language mean.
    """
    _check_grid(pool_grid)
    if isinstance(camera_count, bool) or not isinstance(camera_count, int) or camera_count < 1:
        raise ValueError("camera_count must be a positive integer")
    hidden = np.asarray(prefix_output, dtype=np.float32)
    mask = np.asarray(prefix_mask)
    if hidden.ndim != 2 or hidden.shape[1] < 1 or mask.shape != (hidden.shape[0],) or mask.dtype != np.bool_:
        raise ValueError("prefix_output must be [L,D] and prefix_mask must be bool [L]")
    if len(hidden) <= camera_count * PATCH_GRID * PATCH_GRID:
        raise ValueError("prefix must contain camera patches followed by language tokens")
    if not np.isfinite(hidden[mask]).all():
        raise ValueError("valid prefix tokens contain nonfinite values")
    return _pool_prefix_impl(hidden, mask, camera_count, pool_grid, PATCH_GRID, np)


def _dependencies():
    try:
        # Match openpi-cf/scripts/serve_policy.py: loading checkpoint/data-loader
        # native dependencies after model/tokenizer imports can segfault on Linux.
        # Keep this lazy so importing the encoder or requesting --help stays light.
        import openpi.training.checkpoints  # noqa: F401

        import jax
        import jax.numpy as jnp
        from openpi.models import model as model_module
        from openpi.models import pi0 as pi0_module
        from openpi.models import gemma as gemma_module
        from openpi.models import siglip as siglip_module
        from openpi.policies import policy_config
        from openpi.shared import download
        from openpi.shared import nnx_utils
        from openpi.training import config
    except ImportError as exc:
        raise RuntimeError(
            "Pi05Encoder requires the real openpi-cf JAX environment (OpenPI, JAX, Flax and its dependencies). "
            "Run this command with that environment's interpreter; no substitute encoder is available."
        ) from exc
    if "require_jax" not in inspect.signature(policy_config.create_trained_policy).parameters:
        raise RuntimeError("Installed OpenPI does not expose require_jax; use this repository's openpi-cf environment")
    return jax, jnp, model_module, pi0_module, policy_config, nnx_utils, config, download, gemma_module, siglip_module


class Pi05Encoder:
    """Batch-one frozen final PaliGemma prefix, using the policy's transforms."""

    def __init__(self, config_name, checkpoint_dir, pool_grid=8):
        _check_grid(pool_grid)
        (jax, jnp, model_module, pi0_module, policy_config, nnx_utils, config_module,
         download, gemma_module, siglip_module) = _dependencies()
        config = config_module.get_config(config_name)
        if not getattr(config.model, "pi05", False):
            raise ValueError("Pi05Encoder requires a pi0.5 config")
        if any(getattr(config.model, name, False) for name in (
                "mask_language_tokens", "mask_vision_tokens", "empty_language_instructions", "empty_language_probability")):
            raise ValueError("Pi05Encoder requires unmasked vision and scoring language, without prompt dropout")
        # Resolve once; pass the exact cached/local tree that was hashed to the
        # loader instead of resolving a remote reference independently twice.
        resolved_checkpoint = Path(download.maybe_download(str(checkpoint_dir))).resolve()
        checkpoint_signature = _checkpoint_signature(resolved_checkpoint)
        checkpoint_sha256 = fingerprint_checkpoint(
            resolved_checkpoint, expected_signature=checkpoint_signature, announce=True)
        source_hashes = _source_fingerprints((pi0_module, gemma_module, siglip_module))
        model_config = json.loads(json.dumps(dataclasses.asdict(config.model), sort_keys=True, allow_nan=False))
        policy = policy_config.create_trained_policy(config, str(resolved_checkpoint), require_jax=True)
        _assert_checkpoint_unchanged(resolved_checkpoint, checkpoint_signature)
        if policy.metadata.get("model_backend") != "jax":
            raise ValueError("Pi05Encoder requires a JAX checkpoint")
        model = policy._model
        if not getattr(model, "pi05", False) or any(getattr(model, name, False) for name in (
                "mask_language_tokens", "mask_vision_tokens")):
            raise ValueError("Loaded model must be pi0.5 with unmasked vision and language")
        model.eval()

        def encode_prefix(module, observation):
            observation = model_module.preprocess_observation(None, observation, train=False)
            if tuple(observation.images) != CAMERA_ORDER:
                raise ValueError("Expected the LIBERO base/left-wrist/right-wrist camera order")
            tokens, mask, ar_mask = module.embed_prefix(observation)
            visual_length = len(CAMERA_ORDER) * PATCH_GRID * PATCH_GRID
            if tokens.shape[1] != visual_length + observation.tokenized_prompt.shape[1]:
                raise ValueError("Expected 16x16 patches per camera followed by the prompt")
            positions = jnp.cumsum(mask, axis=1) - 1
            (prefix_out, _), _cache = module.PaliGemma.llm(
                [tokens, None], mask=pi0_module.make_attn_mask(mask, ar_mask), positions=positions,
                deterministic=True,
            )
            # Neither action inputs nor the action expert participate in this call.
            hidden = jax.lax.stop_gradient(prefix_out[0].astype(jnp.float32))
            return _pool_prefix_impl(hidden, mask[0], len(CAMERA_ORDER), pool_grid, PATCH_GRID, jnp)

        self._encode_prefix = nnx_utils.module_jit(types.MethodType(encode_prefix, model))
        self.policy = policy  # Share the frozen backbone with optional guided inference.
        self._input_transform = policy._input_transform
        self._jax, self._jnp, self._model_module = jax, jnp, model_module
        self._metadata = {
            "encoder": "Pi05Encoder", "config_name": str(config_name),
            "checkpoint_sha256": checkpoint_sha256, "checkpoint_scope": "params/** + assets/**",
            "model_config": model_config, "model_source_sha256": source_hashes,
            "backend": "jax", "frozen": True, "batch_size": 1,
            "feature_source": "PaliGemma.llm final-normalized prefix_out",
            "camera_order": list(CAMERA_ORDER), "patch_grid": PATCH_GRID, "pool_grid": pool_grid,
            "camera_pooling": "spatial_masked_mean", "language_pooling": "valid_token_mean",
            "context_tokens": len(CAMERA_ORDER) * pool_grid * pool_grid + 1,
            "image_orientation": "unchanged_from_recording", "image_resize": "policy_input_transform",
            "discrete_state_input": bool(config.model.discrete_state_input),
            "openpi_model_source": pi0_module.__name__,
        }

    @property
    def metadata(self):
        return copy.deepcopy(self._metadata)

    def encode(self, inputs):
        # Intentionally no per-window memoization: changing the scoring prompt
        # must rerun both the tokenizer and the image-language prefix encoder.
        request = prepare_request(inputs)
        transformed = self._input_transform(request)
        batch = self._jax.tree.map(lambda value: self._jnp.asarray(value)[None, ...], transformed)
        observation = self._model_module.Observation.from_dict(batch)
        context, mask = self._encode_prefix(observation)
        context, mask = np.asarray(context, dtype=np.float32), np.asarray(mask, dtype=bool)
        if (context.ndim != 2 or context.shape[0] != self._metadata["context_tokens"]
                or mask.shape != (len(context),) or not np.isfinite(context).all()):
            raise ValueError("Encoder returned invalid prefix features")
        self._metadata["hidden_dim"] = context.shape[1]
        return context, mask
