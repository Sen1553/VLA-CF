"""Explicit held-out evaluation and an action-input removal diagnostic."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .alignment import GradientLabels, evaluate_alignment, format_alignment
from .cache import FeatureCache
from .checkpoint import load_checkpoint
from .common import file_sha256, preference_fingerprint, write_json
from .data import PairIndex
from .engine import evaluate_pairs, make_alignment_predict
from .model import ScorerConfig
from .reporting import format_evaluation, pair_fingerprint


class _ObjectSwaps:
    """Evaluation view of a fully validated split, retaining only requested swaps."""

    def __init__(self, index, object_pair, cache):
        if (not isinstance(object_pair, (tuple, list)) or len(object_pair) != 2
                or not all(isinstance(x, str) and x.strip() for x in object_pair)
                or object_pair[0] == object_pair[1]):
            raise ValueError("Expected two distinct object IDs for --object-pair")
        self.split = index.split
        self.pair_rows, self.matches, self.windows = [], {}, {}
        wanted = set(object_pair)
        swaps = [p for p in index.pair_rows if p["pair_type"] == "instruction_swap"]
        for pair in swaps:
            pos, neg = (index.matches[pair[s + "_match_id"]] for s in ("positive", "negative"))
            if {pos["scoring_object_id"], neg["scoring_object_id"]} != wanted:
                continue
            if pos["window_id"] != neg["window_id"] or pos["scoring_prompt"] == neg["scoring_prompt"]:
                raise ValueError("Expected a single window and distinct instructions for " + pair["pair_id"])
            wid = pos["window_id"]
            self.pair_rows.append(pair)
            self.windows[wid] = index.windows[wid]
            for match in (pos, neg):
                self.matches[match["match_id"]] = match
        if not self.pair_rows:
            raise ValueError("No instruction_swap pairs in {} for the requested objects".format(self.split))

        # The prompts may change the encoded context, but both sides must be
        # evaluated at exactly the same recorded action and proprioception.
        selected = [i for i, mid in enumerate(cache.match_ids) if mid in self.matches]
        row = {cache.match_ids[i]: j for j, i in enumerate(selected)}
        left = [row[p["positive_match_id"]] for p in self.pair_rows]
        right = [row[p["negative_match_id"]] for p in self.pair_rows]
        with h5py.File(cache.path, "r") as handle:
            for key in ("actions", "state"):
                values = handle[key][selected]
                if not np.array_equal(values[left], values[right]):
                    raise ValueError("Cached instruction_swap sides differ in " + key)
        self.coverage = dict(object_ids=sorted(wanted), split_swaps=len(swaps), selected_swaps=len(self.pair_rows),
                             windows=len(self.windows), matches=len(self.matches),
                             initial_states=len({w["split_group_id"] for w in self.windows.values()}),
                             trajectories=len({(w["source_id"], w["trajectory_id"]) for w in self.windows.values()}))

    def iter_unique_windows(self):
        return iter(self.windows.values())


def evaluate(preferences_dir, features, checkpoint, split="validation", batch_size=16,
             ablate_actions=False, *, gradient_labels=None, gradient_eps=None, object_pair=None,
             include_distractors=False):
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
        labels = GradientLabels(gradient_labels, cache, include_distractors=include_distractors)
        labels.require_index(index, cache)
        trained = metadata.get("training_config", {}).get("gradient_alignment", {})
        eps = trained.get("eps", 1e-6) if gradient_eps is None else gradient_eps
        alignment_predict = make_alignment_predict(config, metadata["normalization"], eps)
    elif gradient_eps is not None or include_distractors:
        raise ValueError("--gradient-eps or --include-distractors requires --gradient-labels")
    if object_pair is not None:
        # Validate the complete split before narrowing its denominators. The
        # cache and gradient file must retain their original provenance.
        cache.require_index(index)
        index = _ObjectSwaps(index, object_pair, cache)
    metrics, records = evaluate_pairs(params, config, metadata["normalization"], index, cache,
                                      batch_size, ablate_actions=ablate_actions)
    if object_pair is not None:
        metrics["object_pair"] = index.coverage
    if gradient_labels is not None:
        report = evaluate_alignment(params, index, cache, labels, batch_size, alignment_predict,
                                    group_swaps=object_pair is not None)
        metrics["gradient_alignment"] = dict(report, eps=eps)
    if object_pair is not None and preference_fingerprint(preferences_dir) != cache.fingerprint:
        raise ValueError("Preference indices changed during evaluation")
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
    parser.add_argument("--object-pair", nargs=2, metavar=("ID1", "ID2"),
                        help="Only same-window instruction swaps between these two object IDs, in either order")
    parser.add_argument("--gradient-labels", type=Path, help="Also evaluate action gradients against offline directions")
    parser.add_argument("--include-distractors", action="store_true", help="Report own win and gap vs all legal rivals")
    parser.add_argument("--gradient-eps", type=float, help="Optional gradient norm floor, defaults to checkpoint setting")
    parser.add_argument("--verbose-json", action="store_true", help="Print full JSON instead of the compact summary")
    args = parser.parse_args()
    predictions = args.output.with_name(args.output.stem + "_pairs.jsonl")
    if args.output.exists() or predictions.exists():
        raise FileExistsError("Evaluation outputs already exist; choose new paths")
    result, records = evaluate(args.preferences_dir, args.features, args.checkpoint,
                               args.split, args.batch_size, args.ablate_actions,
                               gradient_labels=args.gradient_labels, gradient_eps=args.gradient_eps,
                               object_pair=args.object_pair, include_distractors=args.include_distractors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with predictions.open("x", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.verbose_json else format_evaluation(result))
    if args.object_pair and not args.verbose_json:
        coverage = result["metrics"]["object_pair"]
        print("Objects {} | swaps={}/{} windows={} trajectories={} initial_states={}".format(
            " / ".join(coverage["object_ids"]), coverage["selected_swaps"], coverage["split_swaps"],
            coverage["windows"], coverage["trajectories"], coverage["initial_states"]))
    if args.gradient_labels is not None and not args.verbose_json:
        print(format_alignment(result["metrics"]["gradient_alignment"]))
    print("Full metrics: {}\nPair scores: {}".format(args.output, predictions))


if __name__ == "__main__":
    main()
