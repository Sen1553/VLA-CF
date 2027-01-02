"""Score instructions at one recorded LIBERO observation and action window."""

import numpy as np

from .checkpoint import load_checkpoint
from .common import file_sha256
from .encoder import CAMERA_ORDER, Pi05Encoder, _check_grid


def validate_checkpoints(checkpoints):
    """Check the frozen scorer comparison without importing OpenPI or JAX."""
    if not checkpoints:
        raise ValueError("Supply at least one scorer checkpoint")
    records = {name: load_checkpoint(path)[2] for name, path in checkpoints.items()}
    first = next(iter(records.values()))
    for name, meta in records.items():
        cfg, encoder = meta["model_config"], meta["encoder"]
        _check_grid(encoder["pool_grid"])
        length = len(CAMERA_ORDER) * encoder["pool_grid"] ** 2 + 1
        if (cfg.get("state_mode") != "none" or cfg["action_mode"] != "full" or cfg["horizon"] != 5
                or encoder["config_name"] != "pi05_libero" or encoder.get("discrete_state_input") is not False
                or encoder["model_config"].get("discrete_state_input") is not False
                or cfg["context_dim"] != encoder["hidden_dim"]
                or cfg["context_length"] != length or encoder["context_tokens"] != length):
            raise ValueError(f"{name} requires a state-free pi05_libero scorer with five raw actions")
        train = meta["training_config"]
        alignment = train.get("gradient_alignment", {})
        weight = alignment.get("weight", 0)
        if name.lower() == "aligned" and (alignment.get("axes") != "xy" or not np.isfinite(weight) or weight <= 0):
            raise ValueError("Aligned requires a checkpoint trained with XY alignment")
        if name.lower() == "full" and "gradient_alignment" in train:
            raise ValueError("Full requires a preference-only checkpoint")
        norm = meta["normalization"]
        mean, std = (np.asarray(norm[k], np.float32) for k in ("action_mean", "action_std"))
        if (mean.shape != (7,) or std.shape != (7,) or not np.isfinite([mean, std]).all()
                or (std <= 0).any() or norm["fit_split"] != "train"):
            raise ValueError(f"Invalid training action normalization for {name}")
        if any(meta[k] != first[k] for k in ("encoder", "model_config", "preferences_fingerprint",
                                             "training_cache_sha256", "normalization")):
            raise ValueError("Scorers must share the encoder, architecture, training data and normalization")
    return records


class FixedPromptGradients:
    """Reuse one batch-one frozen prefix encoder across all windows and scorers."""

    def __init__(self, checkpoint_dir, checkpoints):
        self.checkpoint_sha256 = {name: file_sha256(path) for name, path in checkpoints.items()}
        self.metadata = validate_checkpoints(checkpoints)
        expected = next(iter(self.metadata.values()))["encoder"]
        grid = expected["pool_grid"]
        self.encoder = Pi05Encoder("pi05_libero", checkpoint_dir, pool_grid=grid)
        actual = self.encoder.metadata
        # Pi05Encoder learns the width on the first encode. Check each actual shape below.
        actual.setdefault("hidden_dim", expected["hidden_dim"])
        if actual != expected:
            raise ValueError("Online backbone, source or preprocessing differs from scorer export")
        self._shape = (expected["context_tokens"], expected["hidden_dim"])
        # LIBERO has base and left wrist views, a padded right wrist, and pooled language.
        self._mask = np.repeat([True, True, False, True], [grid ** 2] * 3 + [1])

        # The encoder must import OpenPI checkpoint dependencies before JAX on Linux.
        from .inference import PickScorer

        self.scorers = {}
        for name, path in checkpoints.items():
            scorer = PickScorer(path)
            if file_sha256(path) != self.checkpoint_sha256[name] or scorer.metadata != self.metadata[name]:
                raise ValueError(f"{name} checkpoint changed during initialization")
            scorer.config.validate()
            self.scorers[name] = scorer

    def score(self, window, prompts):
        """Return scores [3] and d(score)/d(raw XY) [3,5,2] in prompt order per head.

        Preserve zero gradients. No flow scaling, clipping, gradient normalization or sampling.
        """
        if isinstance(prompts, str) or len(prompts) != 3:
            raise ValueError("Expected three nonempty instructions")
        return self.score_prompts(window, prompts)

    def score_prompts(self, window, prompts):
        """Score any nonempty prompt set, e.g. two movable targets in a paired layout."""
        if (isinstance(prompts, str) or not len(prompts)
                or any(not isinstance(p, str) or not p.strip() for p in prompts)):
            raise ValueError("Expected nonempty instructions")
        obs = {key: np.asarray(window[key]) for key in ("image", "wrist_image", "state")}
        for key in ("image", "wrist_image"):
            if obs[key].shape != (224, 224, 3) or obs[key].dtype != np.uint8:
                raise ValueError(f"Expected {key} to be a 224x224 uint8 RGB frame")
        if obs["state"].shape != (8,) or not np.isfinite(obs["state"]).all():
            raise ValueError("Expected a finite recorded state [8]")
        actions = np.asarray(window["actions"], dtype=np.float32)
        if actions.shape != (5, 7) or not np.isfinite(actions).all():
            raise ValueError("Expected finite raw recorded actions [5,7]")

        state = np.zeros((1, 8), np.float32)
        result = {name: dict(scores=np.empty(len(prompts), np.float32), gradients=np.empty((len(prompts), 5, 2), np.float32))
                  for name in self.scorers}
        for i, prompt in enumerate(prompts):
            context, mask = self.encoder.encode(dict(obs, prompt=prompt))
            if context.shape != self._shape or mask.dtype != np.bool_ or not np.array_equal(mask, self._mask):
                raise ValueError("Unexpected LIBERO prefix shape or camera/language mask")
            # Match the float16 cache round trip in serve_guided.GuidedPickPolicy.
            context = context.astype(np.float16).astype(np.float32)
            if not np.isfinite(context).all():
                raise ValueError("Nonfinite prefix after float16 conversion")
            inputs = (context[None], mask[None], state, actions[None])
            for name, scorer in self.scorers.items():
                value = np.asarray(scorer(*inputs), dtype=np.float32)
                grad = np.asarray(scorer.action_gradient(*inputs), dtype=np.float32)
                if value.shape != (1,) or grad.shape != (1, 5, 7):
                    raise ValueError(f"Unexpected {name} score or action gradient shape")
                if not np.isfinite(value).all() or not np.isfinite(grad).all():
                    raise FloatingPointError(f"Nonfinite {name} score or action gradient at prompt {i}")
                result[name]["scores"][i] = value[0]
                result[name]["gradients"][i] = grad[0, :, :2]
        return result
