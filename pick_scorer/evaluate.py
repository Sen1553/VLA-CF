"""Explicit held-out evaluation and an action-input removal diagnostic."""

import argparse
import json
from pathlib import Path

from .cache import FeatureCache
from .checkpoint import load_checkpoint
from .common import file_sha256, write_json
from .data import PairIndex
from .engine import evaluate_pairs
from .model import ScorerConfig
from .reporting import format_evaluation, pair_fingerprint


def evaluate(preferences_dir, features, checkpoint, split="validation", batch_size=16,
             ablate_actions=False):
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
    metrics, records = evaluate_pairs(params, config, metadata["normalization"], index, cache,
                                      batch_size, ablate_actions=ablate_actions)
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
    parser.add_argument("--verbose-json", action="store_true", help="Print full JSON instead of the compact summary")
    args = parser.parse_args()
    predictions = args.output.with_name(args.output.stem + "_pairs.jsonl")
    if args.output.exists() or predictions.exists():
        raise FileExistsError("Evaluation outputs already exist; choose new paths")
    result, records = evaluate(args.preferences_dir, args.features, args.checkpoint,
                               args.split, args.batch_size, args.ablate_actions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with predictions.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.verbose_json else format_evaluation(result))
    print("Full metrics: {}\nPair scores: {}".format(args.output, predictions))


if __name__ == "__main__":
    main()
