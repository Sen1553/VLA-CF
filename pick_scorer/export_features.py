"""Export real frozen pi0.5 features for each instruction-conditioned match.

python -m pick_scorer.export_features --preferences-dir preferences \
    --checkpoint-dir checkpoints/pi05_libero --output features.hdf5
"""

import argparse
import dataclasses
import json
from pathlib import Path

import h5py
import numpy as np

from eval.pick_preference_dataset import PreferenceDataset
from .encoder import Pi05Encoder


SCHEMA = "pick_scorer_features_v1"


@dataclasses.dataclass
class Args:
    preferences_dir: Path
    checkpoint_dir: str
    output: Path
    config_name: str = "pi05_libero"
    splits: tuple = ("train", "validation")
    pool_grid: int = 8
    check_source_hash: bool = True


def _match_rows(directory, splits):
    with (directory / "matches.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return sorted((row for row in rows if row["split"] in splits), key=lambda row: row["match_id"])


def export_features(args):
    # Import here so --help and encoder-only tests do not require other stages.
    from .common import preference_fingerprint

    directory, output = Path(args.preferences_dir).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError("Feature output already exists; choose a new path: {}".format(output))
    if (not args.splits or len(set(args.splits)) != len(args.splits)
            or not set(args.splits).issubset({"train", "validation", "test"})):
        raise ValueError("splits must contain distinct train, validation and/or test names")
    dataset = PreferenceDataset(directory)
    source_reports = dataset.validate_sources(check_hash=args.check_source_hash)
    source_stats = {row["path"]: (Path(row["path"]).stat().st_size, Path(row["path"]).stat().st_mtime_ns)
                    for row in source_reports}
    fingerprint = preference_fingerprint(directory)
    rows = _match_rows(directory, args.splits)
    if not rows:
        raise ValueError("No matches in requested splits")
    encoder = Pi05Encoder(args.config_name, args.checkpoint_dir, pool_grid=args.pool_grid)
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "x") as handle:
        handle.attrs.update({"schema": SCHEMA, "run_status": "in_progress",
                             "preferences_fingerprint": fingerprint,
                             "encoder_json": json.dumps(encoder.metadata, sort_keys=True),
                             "source_hash_verified": bool(args.check_source_hash)})
        text_dtype = h5py.string_dtype("utf-8")
        for name, key in (("match_ids", "match_id"), ("window_ids", "window_id"), ("splits", "split")):
            handle.create_dataset(name, data=np.asarray([row[key] for row in rows], dtype=text_dtype))
        handle.create_dataset("state", shape=(len(rows), 8), dtype=np.float32)
        handle.create_dataset("actions", shape=(len(rows), 5, 7), dtype=np.float32)
        try:
            for index, row in enumerate(rows):
                inputs = dataset.load_match(row["match_id"])["inputs"]
                state, actions = np.asarray(inputs["state"], dtype=np.float32), np.asarray(inputs["actions"], dtype=np.float32)
                if (state.shape != (8,) or actions.shape != (5, 7)
                        or not np.isfinite(state).all() or not np.isfinite(actions).all()):
                    raise ValueError("Feature export requires finite state(8) and executed actions(5,7)")
                # One encode call per match, including instruction swaps of the
                # same window. Raw actions are not sent to the frozen backbone.
                context, mask = encoder.encode({key: inputs[key] for key in ("image", "wrist_image", "state", "prompt")})
                context, mask = np.asarray(context), np.asarray(mask)
                if (context.ndim != 2 or not all(context.shape) or mask.shape != (len(context),)
                        or mask.dtype != np.bool_ or not mask.any() or not np.isfinite(context).all()):
                    raise ValueError("Encoder must return finite context[L,D] and a nonempty bool mask[L]")
                with np.errstate(over="ignore", invalid="ignore"):
                    half_context = context.astype(np.float16)
                if not np.isfinite(half_context).all():
                    raise ValueError("Encoder features cannot be represented as finite float16")
                if index == 0:
                    handle.create_dataset("context", shape=(len(rows),) + context.shape, dtype=np.float16,
                                          chunks=(1,) + context.shape, compression="lzf")
                    handle.create_dataset("context_mask", shape=(len(rows), len(context)), dtype=bool)
                elif handle["context"].shape[1:] != context.shape:
                    raise ValueError("Encoder feature shape changed between matches")
                handle["context"][index] = half_context
                handle["context_mask"][index] = mask
                handle["state"][index] = state
                handle["actions"][index] = actions
                if index == 0 or (index + 1) % 100 == 0:
                    print("Encoded {}/{} matches".format(index + 1, len(rows)), flush=True)
            if preference_fingerprint(directory) != fingerprint:
                raise ValueError("Preference indices changed during export")
            for path, expected in source_stats.items():
                stat = Path(path).stat()
                if (stat.st_size, stat.st_mtime_ns) != expected:
                    raise ValueError("Source HDF5 changed during export: {}".format(path))
            handle.attrs["encoder_json"] = json.dumps(encoder.metadata, sort_keys=True)
            handle.flush()
            handle.attrs["run_status"] = "complete"
            handle.flush()
        except BaseException:
            handle.attrs["run_status"] = "failed"
            handle.flush()
            raise
    print("Wrote {} matches to {}".format(len(rows), output), flush=True)
    return {"output": str(output), "matches": len(rows), "splits": list(args.splits)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preferences-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-name", default="pi05_libero")
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=["train", "validation"])
    parser.add_argument("--pool-grid", type=int, default=8)
    parser.add_argument("--skip-source-hash", action="store_true", help="Skip full SHA-256 verification; sizes remain checked")
    parsed = parser.parse_args(argv)
    export_features(Args(parsed.preferences_dir, parsed.checkpoint_dir, parsed.output,
                         parsed.config_name, tuple(parsed.splits), parsed.pool_grid, not parsed.skip_source_hash))


if __name__ == "__main__":
    main()
