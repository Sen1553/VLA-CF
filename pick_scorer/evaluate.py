"""Explicit held-out evaluation and an action-input removal diagnostic."""

import argparse
import json
from pathlib import Path

from .alignment import GradientLabels, evaluate_alignment, format_alignment
from .cache import FeatureCache
from .checkpoint import load_checkpoint
from .common import file_sha256, write_json
from .data import PairIndex
from .engine import evaluate_pairs, make_alignment_predict
from .model import ScorerConfig
from .reporting import format_evaluation, pair_fingerprint


def evaluate(preferences_dir, features, checkpoint, split="validation", batch_size=16,
             ablate_actions=False, *, gradient_labels=None, gradient_eps=None):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError("Checkpoint not found: {}. Use best.npz inside the actual training --output-dir.".format(checkpoint))
    checkpoint_hash = file_sha256(checkpoint)
    index = PairIndex(preferences_dir, split)
    cache = FeatureCache(features, preferences_dir)
    params, _, metadata = load_checkpoint(checkpoint)
    if metadata["preferences_fingerprint"] != cache.fingerprint or metadata["encoder"] != cache.encoder_metadata:
        raise ValueError("Checkpoint data/encoder provenance differs from cache")
    config = ScorerConfig(**metadata["model_config"])
    if (config.context_dim, config.context_length, config.horizon) != (
            cache.context_dim, cache.context_length, cache.horizon):
        raise ValueError("Checkpoint and feature dimensions disagree")
    if gradient_labels is not None:
        if ablate_actions or config.action_mode != "full":
            raise ValueError("Gradient metrics require an unmasked action-conditioned scorer")
        labels = GradientLabels(gradient_labels, cache)
        labels.require_index(index, cache)
        trained = metadata.get("training_config", {}).get("gradient_alignment", {})
        eps = trained.get("eps", 1e-6) if gradient_eps is None else gradient_eps
        alignment_predict = make_alignment_predict(config, metadata["normalization"], eps)
    elif gradient_eps is not None:
        raise ValueError("--gradient-eps requires --gradient-labels")
    metrics, records = evaluate_pairs(params, config, metadata["normalization"], index, cache,
                                      batch_size, ablate_actions=ablate_actions)
    if gradient_labels is not None:
        report = evaluate_alignment(params, index, cache, labels, batch_size, alignment_predict)
        metrics["gradient_alignment"] = dict(report, eps=eps)
    if file_sha256(checkpoint) != checkpoint_hash:
        raise ValueError("Checkpoint changed during evaluation")
    return {"checkpoint_epoch": metadata["epoch"], "action_mode": config.action_mode, "state_mode": config.state_mode,
            "checkpoint_sha256": checkpoint_hash, "preferences_fingerprint": cache.fingerprint,
            "pair_set_sha256": pair_fingerprint(records),
            "feature_cache_sha256": cache.sha256, "metrics": metrics}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preferences-dir", "features", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ablate-actions", action="store_true")
    parser.add_argument("--gradient-labels", type=Path, help="Also evaluate action gradients against offline directions")
    parser.add_argument("--gradient-eps", type=float, help="Optional gradient norm floor, defaults to checkpoint setting")
    parser.add_argument("--verbose-json", action="store_true", help="Print full JSON instead of the compact summary")
    args = parser.parse_args()
    predictions = args.output.with_name(args.output.stem + "_pairs.jsonl")
    if args.output.exists() or predictions.exists():
        raise FileExistsError("Evaluation outputs already exist; choose new paths")
    result, records = evaluate(args.preferences_dir, args.features, args.checkpoint,
                               args.split, args.batch_size, args.ablate_actions,
                               gradient_labels=args.gradient_labels, gradient_eps=args.gradient_eps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with predictions.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.verbose_json else format_evaluation(result))
    if args.gradient_labels is not None and not args.verbose_json:
        print(format_alignment(result["metrics"]["gradient_alignment"]))
    print("Full metrics: {}\nPair scores: {}".format(args.output, predictions))


if __name__ == "__main__":
    main()
