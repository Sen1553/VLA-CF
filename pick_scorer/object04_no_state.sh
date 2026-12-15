#!/usr/bin/env bash
# Object04 from fresh rollouts. Run one stage at a time from the repo root.
# Use the same EXP in both terminals. Keep the two Python environments separate.
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:-help}
EXP=${EXP:-object04_fresh_01}
if [[ ! $EXP =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "Use a simple experiment name for EXP" >&2
  exit 2
fi
DATA="datasets/libero_cf_pick/$EXP"
RAW="$DATA/picks.hdf5"
PREF="$DATA/preferences"
FEAT="$DATA/pi05_features.hdf5"
RUN="outputs/pick_scorer/$EXP"
HEAD="$RUN/scorer_no_state.npz"
PI=${PI:-"$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero"}
ONLINE="$DATA/online"

case "$stage" in
  policy|export|train|verify|evaluate|gradients|baseline|guided)
    export PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
    ;;
esac

case "$stage" in
  policy)
    python openpi-cf/scripts/serve_policy.py --env LIBERO --port 8000 --modality vision_language \
      policy:checkpoint --policy.config pi05_libero --policy.dir "$PI"
    ;;
  collect)
    python eval/collect_pick_data.py --args.host 127.0.0.1 --args.port 8000 \
      --args.task_suite_name libero_cf_object --args.task_ids 3 \
      --args.num_init_states 50 --args.repeats_per_init 2 --args.seed 7 \
      --args.expected_modality vision_language --args.replan_steps 5 \
      --args.finish_query_after_pick --args.save_video --args.stop_on_error \
      --args.output_path "$RAW"
    ;;
  inspect)
    python eval/inspect_pick_data.py --args.hdf5_path "$RAW" --args.list_limit 0
    ;;
  windows)
    python eval/pick_action_windows.py --args.hdf5_path "$RAW" --args.window_length 5 \
      --args.output_path "$DATA/windows5.jsonl"
    ;;
  preferences)
    python eval/build_pick_preferences.py --args.hdf5_path "$RAW" --args.window_length 5 \
      --args.seed 7 --args.train_fraction 0.7 --args.validation_fraction 0.1 --args.output_dir "$PREF"
    python - "$PREF" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
report = json.loads((p / "report.json").read_text(encoding="utf-8"))
print("Training-supported objects", report["pairing"]["active_objects"])
print("Selected phases", report["selected_phases"])
if report.get("target_selection"):
    print("Early links by split", report["target_selection"]["links_by_split"])
for split in ("train", "validation"):
    n = report["pairing"]["split_counts"][split]["pairs"]
    print(split, "pairs", n)
    if not n:
        raise SystemExit("No pairs in " + split + ". Check report.json before training.")
PY
    ;;
  export)
    python -m pick_scorer.export_features --preferences-dir "$PREF" --checkpoint-dir "$PI" \
      --config-name pi05_libero --splits train validation --output "$FEAT"
    ;;
  train)
    python -m pick_scorer.train --preferences-dir "$PREF" --features "$FEAT" \
      --output-dir "$RUN" --state-mode none --action-mode full --seed 7
    ;;
  verify)
    # The training checkpoint keeps optimizer state and feature statistics for resuming.
    # Save a separate inference copy and check independence on real validation inputs.
    python - "$PREF" "$FEAT" "$RUN/best.npz" "$HEAD" <<'PY'
import sys, tempfile
from pathlib import Path
import numpy as np
from pick_scorer.cache import FeatureCache
from pick_scorer.checkpoint import load_checkpoint, save_checkpoint
from pick_scorer.data import PairIndex
from pick_scorer.inference import PickScorer

pref, features, source, dest = map(Path, sys.argv[1:])
if dest.exists():
    raise FileExistsError(dest)
params, _, meta = load_checkpoint(source)
cfg = meta["model_config"]
if cfg.get("state_mode") != "none" or "state" in params:
    raise SystemExit("Expected --state-mode none and no state projection")
if cfg["action_mode"] != "full" or cfg["horizon"] != 5:
    raise SystemExit("Expected five-step action inputs")
if meta["encoder"].get("discrete_state_input") is not False:
    raise SystemExit("State tokens are not allowed")
cache = FeatureCache(features, pref)
if (meta["preferences_fingerprint"] != cache.fingerprint or meta["encoder"] != cache.encoder_metadata
        or meta["training_cache_sha256"] != cache.sha256):
    raise SystemExit("Training inputs do not match this checkpoint")
index = PairIndex(pref, "validation")
cache.require_index(index)
batch = cache.fetch(sorted(index.matches)[:8])
context, mask, state, actions = (batch[k] for k in ("context", "context_mask", "state", "actions"))
other = state + np.arange(1, 9, dtype=np.float32)
for key in ("state_mean", "state_std"):
    meta["normalization"].pop(key, None)
with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
    candidate = Path(tmp) / dest.name
    save_checkpoint(candidate, params, {}, meta)
    model = PickScorer(candidate)
    for label, fn in (("score", model), ("action gradient", model.action_gradient)):
        a = np.asarray(fn(context, mask, state, actions))
        b = np.asarray(fn(context, mask, other, actions))
        if not np.isfinite(a).all() or not np.array_equal(a, b):
            raise SystemExit("Invalid or state-dependent " + label)
        print(label, "shape", a.shape, "max change after varying state", np.max(np.abs(a-b)))
    candidate.rename(dest)
print("PASS state_mode=none, discrete_state_input=False, no state projection or state statistics")
print("Inference checkpoint", dest)
PY
    ;;
  evaluate)
    args=(--preferences-dir "$PREF" --features "$FEAT" --checkpoint "$HEAD" --split validation)
    python -m pick_scorer.evaluate "${args[@]}" --output "$RUN/normal.json"
    python -m pick_scorer.evaluate "${args[@]}" --ablate-actions --output "$RUN/masked.json"
    python -m pick_scorer.compare --full "$RUN/normal.json" --ablated "$RUN/masked.json"
    ;;
  gradients)
    python -m pick_scorer.gradient_diagnostics --preferences-dir "$PREF" --features "$FEAT" \
      --checkpoint "$HEAD" --split validation --step-norm 0.05 --seed 7 \
      --output "$RUN/gradients.json" --replay-output "$RUN/replay.jsonl"
    ;;
  replay-check)
    python -m eval.replay_pick_guidance --preferences-dir "$PREF" --replay-input "$RUN/replay.jsonl" \
      --validate-only --output "$RUN/replay_inputs_checked.json"
    ;;
  replay)
    python -m eval.replay_pick_guidance --preferences-dir "$PREF" --replay-input "$RUN/replay.jsonl" \
      --output "$RUN/replay_report.json"
    ;;
  baseline|guided)
    strength=0
    if [[ $stage == guided ]]; then
      strength=0.1
    fi
    python -m pick_scorer.serve_guided --preferences-dir "$PREF" --checkpoint-dir "$PI" \
      --checkpoint "$HEAD" --strength "$strength" --max-time 0.5 --seed 7 --port 8001
    ;;
  rollout-baseline|rollout-guided)
    arm=${stage#rollout-}
    mapfile -t ids < <(python - "$PREF/episodes.jsonl" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    ids = {r["init_state_id"] for r in map(json.loads, f) if r["split"] == "validation"}
for i in sorted(ids):
    print(i)
PY
    )
    if (( ${#ids[@]} == 0 )); then
      echo "No validation IDs. Stopping before collection." >&2
      exit 1
    fi
    for item in salad_dressing bbq_sauce; do
      python eval/collect_pick_data.py --args.host 127.0.0.1 --args.port 8001 \
        --args.task_suite_name libero_cf_object --args.task_ids 3 --args.init_state_ids "${ids[@]}" \
        --args.repeats_per_init 2 --args.seed 7 --args.replan_steps 5 --args.stop_on_error \
        --args.expected_modality vision_language --args.requested_object_id "${item}_1" \
        --args.prompt_override "pick up the ${item//_/ } and place it in the basket" \
        --args.output_path "$ONLINE/${arm}_${item}.hdf5"
    done
    ;;
  compare)
    python -m eval.compare_pick_guidance \
      --baseline "$ONLINE/baseline_salad_dressing.hdf5" "$ONLINE/baseline_bbq_sauce.hdf5" \
      --guided "$ONLINE/guided_salad_dressing.hdf5" "$ONLINE/guided_bbq_sauce.hdf5" \
      --output "$ONLINE/paired_results.json"
    ;;
  *)
    echo "Usage: bash pick_scorer/object04_no_state.sh STAGE"
    echo "OpenPI: policy | export | train | verify | evaluate | gradients | baseline | guided"
    echo "LIBERO-CF: collect | inspect | windows | preferences | replay-check | replay | rollout-baseline | rollout-guided | compare"
    if [[ $stage != help ]]; then exit 2; fi
    ;;
esac
