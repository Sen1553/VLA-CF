"""Re-evaluate a single recorded Train6 query in the OpenPI Python process.

Use one evaluator per process, serially. Both requests go through the online
adapter with the recorded observation, prompt and per-query key. The disabled
branch samples a fresh *local* control even at states visited by a guided arm.
"""

import numpy as np

from pick_scorer.encoder import prepare_request
from pick_scorer.serve_guided import GuidedPickPolicy


FLOW_TIMES = (0.5, 0.4, 0.3, 0.2, 0.1)


def _checked(value, shape, name):
    a = np.asarray(value)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} with shape {shape}")
    return a


def build(pi, checkpoint, seed=7, *, trace=False, strength=3.0):
    """Load a frozen XY head once and return a keyword-only query evaluator.

    base, guided: first five raw 7D controls with identical policy noise.
    gradient: dS/dXY on the first five raw controls of the unguided sample.
    flow_gradients (trace=True): dS/dXY on each successive clean estimate
    inside the guided sampler, in FLOW_TIMES order. These are raw derivatives,
    before multiplication by the output transform scale and unit normalization.
    """
    records = []

    def record(time, raw_gradient):
        records.append((float(time), np.array(raw_gradient, copy=True)))

    policy = GuidedPickPolicy(
        None, pi, checkpoint, seed=seed, axes="xy", strength=float(strength), max_time=0.5,
        normalization="unit", gradient_observer=record if trace else None)
    if policy.scorer.config.state_mode != "none":
        raise ValueError("Train6 requires a state-free scorer")

    def evaluate(*, image, wrist_image, state, prompt, key):
        if (isinstance(key, bool) or not isinstance(key, (int, np.integer))
                or not 0 <= int(key) < 2**32):
            raise ValueError("Expected uint32 guidance_query_key")
        inputs = dict(image=image, wrist_image=wrist_image, state=state, prompt=prompt)
        for camera in ("image", "wrist_image"):
            if np.shape(inputs[camera]) != (224, 224, 3):
                raise ValueError(f"Expected 224x224 RGB {camera}")

        def sample(enabled):
            request = prepare_request(inputs)
            request.update(guidance_query_key=int(key), guidance_enabled=enabled)
            actions = policy.infer(request)["actions"]
            return _checked(actions, (10, 7), "sampled actions")[:5].copy()

        records.clear()
        base = sample(False)
        result = dict(base=base, guided=sample(True))
        if trace:
            import jax

            jax.effects_barrier()
            times = [t for t, _ in records]
            if len(times) != len(FLOW_TIMES) or not np.allclose(times, FLOW_TIMES, atol=1e-6, rtol=0):
                raise ValueError(f"Expected guidance at {FLOW_TIMES}, received {times}")
            grads = np.stack([g for _, g in records])
            result["flow_gradients"] = _checked(grads, (5, 1, 5, 2), "flow gradients")[:, 0]

        # Use the same float16 prefix round trip as the online guidance head.
        context, mask = policy.encoder.encode(inputs)
        context = context.astype(np.float16).astype(np.float32)
        grad = policy.scorer.action_gradient(context[None], mask[None], np.zeros((1, 8), np.float32),
                                             base[None].astype(np.float32))
        result["gradient"] = _checked(grad, (1, 5, 7), "score gradient")[0, :, :2]
        return result

    return evaluate
