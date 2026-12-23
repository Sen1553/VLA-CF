# Source this file into each Bash terminal from the VLA-CF repository root.
if [ -z "${BASH_VERSION:-}" ]; then
  echo 'Open Bash, then run: source pick_scorer/mt6_commands.bash' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  echo 'Run in the current shell: source pick_scorer/mt6_commands.bash' >&2
  exit 2
fi
if [[ ! -f pick_scorer/evaluate.py || ! -f eval/main_cf.py ]]; then
  echo 'Run source pick_scorer/mt6_commands.bash from the VLA-CF repository root.' >&2
  return 2
fi
LAB="$PWD/libero-cf-3820/bin/python"
PY="$PWD/openpi-cf/.venv/bin/python"
V3="$PWD/datasets/libero_cf_pick/hybrid_v3_full"
PREF="$V3/holdout_spatial10"
RUN="$PWD/outputs/pick_scorer/hybrid_v3_full"
J="$RUN/jacobian_xy_r005_seed7_v1"
FULL="$RUN/full/best.npz"
ALIGNED="$RUN/aligned_xy_full_approach_w010_seed7/best.npz"
PI="${PI:-$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero}"
MT_VAL="${MT_VAL:-$J/labels_xy_full_approach_trainval.npz}"
MT_TEST="${MT_TEST:-$J/labels_xy_full_approach_test.npz}"
MT_TAG="${MT_TAG:-mt6_v1}"
MT_ROOT="$RUN/$MT_TAG"
MT_TASKS=(object01 ood05 spatial10 object09 ood01 object04)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_triton_gemm=false}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# task arguments: suite, zero-based simulator ID, split, requested object, alternative
_mt_task() {
  case "$1" in
    object01)  set -- object 0 validation cream_cheese_1 alphabet_soup_1 ;;
    object04)  set -- object 3 validation salad_dressing_1 bbq_sauce_1 ;;
    object09)  set -- object 8 validation alphabet_soup_1 chocolate_pudding_1 ;;
    ood01)     set -- ood 0 validation coke_1 akita_black_bowl_1 ;;
    ood05)     set -- ood 4 validation cup_1 akita_black_bowl_1 ;;
    spatial10) set -- spatial 9 test akita_black_bowl_2 akita_black_bowl_1 ;;
    *) echo "Unknown task: $1" >&2; return 2 ;;
  esac
  suite="$1"; tid="$2"; split="$3"; requested="$4"; rival="$5"
  label_file="$MT_VAL"
  if [[ $split == test ]]; then label_file="$MT_TEST"; fi
}

_mt_ckpt() {
  case "$1" in
    full) printf '%s\n' "$FULL" ;;
    aligned) printf '%s\n' "$ALIGNED" ;;
    *) echo 'Use full or aligned' >&2; return 2 ;;
  esac
}

# Isolate the simulator from ~/.libero/config.yaml and other LIBERO checkouts.
_mt_libero_config() {
  "$LAB" - "$MT_ROOT" <<'PY'
import hashlib
from pathlib import Path
import sys
import yaml

repo = Path.cwd()
root = repo / "libero/libero"
paths = dict(benchmark_root=root, bddl_files=root/"bddl_files", init_states=root/"init_files",
             assets=root/"assets", conditions=root/"conditions", datasets=repo/"datasets")
for key, path in paths.items():
    if key != "datasets" and not path.is_dir():
        raise SystemExit(f"Missing local LIBERO {key}: {path}")
config = {key: str(path) for key, path in paths.items()}
directory = Path(sys.argv[1]) / ("libero_config_" + hashlib.sha256(str(root).encode()).hexdigest()[:12])
directory.mkdir(parents=True, exist_ok=True)
file = directory / "config.yaml"
if not file.exists():
    with file.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream)
if yaml.safe_load(file.read_text(encoding="utf-8")) != config:
    raise SystemExit(f"Unexpected MT6 LIBERO configuration in {file}")
print(directory)
PY
}

# Find a matching cache only when the user has not set FEAT.
mt_check() {
  local f t suite tid split requested rival label_file
  local -a jobs=()
  for f in "$LAB" "$PY" "$FULL" "$ALIGNED" "$MT_VAL" "$MT_TEST" "$PREF/manifest.json" \
    eval/compare_online_scorers.py eval/compare_pick_replays.py; do
    [[ -f $f ]] || { echo "Missing $f" >&2; return 1; }
  done
  grep -q -- '--object-pair' pick_scorer/evaluate.py || { echo 'Update pick_scorer.evaluate'; return 1; }
  grep -q -- '--evaluations' eval/compare_pick_replays.py || { echo 'Update eval.compare_pick_replays'; return 1; }
  if [[ ! -f ${FEAT:-} ]]; then
    FEAT=$("$PY" - "$V3" "$RUN" <<'PY'
import json, sys
from pathlib import Path
import h5py
from pick_scorer.common import file_sha256
run = json.loads((Path(sys.argv[2])/"full/run.json").read_text())
for root in map(Path, sys.argv[1:]):
    for p in root.rglob("*.h*5"):
        if p.suffix not in (".hdf5", ".h5") or not p.is_file():
            continue
        try:
            with h5py.File(p, "r") as h:
                if h.attrs.get("preferences_fingerprint") != run["preferences_fingerprint"]:
                    continue
        except OSError:
            continue
        if file_sha256(p) == run["training_cache_sha256"]:
            print(p)
            raise SystemExit(0)
raise SystemExit("Set FEAT to the feature HDF5 used for the previous test")
PY
    ) || return 1
  fi
  printf 'Feature file: %s\nOutput: %s\n' "$FEAT" "$MT_ROOT"
  for t in "${MT_TASKS[@]}"; do
    _mt_task "$t" || return
    jobs+=("$t,$suite,$tid,$split,$requested,$rival")
  done
  "$PY" - "$PREF" "$FEAT" "$MT_VAL" "$MT_TEST" "${jobs[@]}" <<'PY'
import sys
from collections import Counter
from pathlib import Path
from pick_scorer.alignment import GradientLabels
from pick_scorer.cache import FeatureCache
from pick_scorer.data import PairIndex
pref = Path(sys.argv[1])
cache = FeatureCache(sys.argv[2], pref)
failed = []
print("Task        Split       Swaps   Valid   Wrong   Matched   States")
for split, path in zip(("validation", "test"), sys.argv[3:5]):
    index = PairIndex(pref, split)
    labels = GradientLabels(path, cache)
    labels.require_index(index, cache)
    meta = labels.identity
    if (meta["axes"], meta["method"], meta["settings"]["phase"]) != ("xy", "full", "approach"):
        raise SystemExit("Expected XY full approach labels for "+split)
    for item in sys.argv[5:]:
        task, suite, tid, part, wanted, rival = item.split(",")
        if part != split:
            continue
        prefix = f"libero_cf_{suite}/{int(tid)+1:02d}-"
        counts, states, unexpected = Counter(), set(), set()
        for p in index.pair_rows:
            if p["pair_type"] != "instruction_swap":
                continue
            a,b = (index.matches[p[side+"_match_id"]] for side in ("positive", "negative"))
            if {a["scoring_object_id"], b["scoring_object_id"]} != {wanted,rival}:
                continue
            w = index.windows[a["window_id"]]
            key = w.get("task_key") or p.get("task_key", "")
            if not key.startswith(prefix) or w.get("collection_prompt") != (a if a["scoring_object_id"] == wanted else b)["scoring_prompt"]:
                unexpected.add(key)
            counts["all"] += 1
            if all(labels.valid[labels.row[x["match_id"]]] for x in (a,b)):
                counts["valid"] += 1
                counts["matched" if a["scoring_object_id"]==wanted else "wrong"] += 1
                states.add(w["split_group_id"])
        print(f"{task:11} {split:11} {counts['all']:5} {counts['valid']:7} {counts['wrong']:7} {counts['matched']:9} {len(states):8}")
        if unexpected or not counts["valid"]:
            failed.append((task, sorted(unexpected) or ["no valid swaps"]))
if failed:
    raise SystemExit("Do not run these offline tasks until checked: "+str(failed))
PY
}

# Stage 1. Run Full and Aligned separately if a previous command was interrupted.
mt_eval() {
  local t="$1" model ckpt suite tid split requested rival label_file
  _mt_task "$t" || return
  if [[ ! -f ${FEAT:-} ]]; then mt_check || return; fi
  local -a models=(full aligned)
  if [[ -n ${2:-} ]]; then models=("$2"); fi
  for model in "${models[@]}"; do
    ckpt=$(_mt_ckpt "$model") || return
    "$PY" -u -m pick_scorer.evaluate --preferences-dir "$PREF" --features "$FEAT" \
      --split "$split" --object-pair "$requested" "$rival" --gradient-labels "$label_file" \
      --checkpoint "$ckpt" --output "$MT_ROOT/$t/$model.json" || return
  done
}

# Stage 2. Export the two plans. Spatial10 can reuse the verified old XY run.
_mt_old() {
  local a="$RUN/ablation_spatial10_v1"
  if [[ $1 == spatial10 && -f $a/xy05.json && -f $a/xy05.jsonl && -f $a/manifest.json ]]; then
    printf '%s\n' "$a/xy05"
  else
    printf '%s\n' "$MT_ROOT/$1/full_xy05"
  fi
}

mt_export() {
  local t="$1" model ckpt suite tid split requested rival label_file base
  _mt_task "$t" || return
  if [[ ! -f ${FEAT:-} ]]; then mt_check || return; fi
  local -a models=(full aligned)
  if [[ -n ${2:-} ]]; then models=("$2"); fi
  for model in "${models[@]}"; do
    ckpt=$(_mt_ckpt "$model") || return
    base="$MT_ROOT/$t/${model}_xy05"
    if [[ $model == full && $(_mt_old "$t") != "$base" ]]; then
      echo "Reusing $(_mt_old "$t").json"; continue
    fi
    "$PY" -u -m pick_scorer.gradient_diagnostics --preferences-dir "$PREF" --features "$FEAT" \
      --split "$split" --object-pair "$requested" "$rival" --checkpoint "$ckpt" \
      --guidance-axes xy --guidance-steps 5 --step-norm 0.05 --xyz-limit 1.0 --seed 7 \
      --output "${base}_diagnostics.json" --replay-output "$base.jsonl" || return
  done
}

mt_replay() {
  local t="$1" model base suite tid split requested rival label_file suffix=""
  local -a options=() models=(full aligned)
  _mt_task "$t" || return
  case "${2:-run}" in
    check) options=(--validate-only); suffix=_checked ;;
    pilot) options=(--limit 5); suffix=_pilot5 ;;
    run) ;;
    *) echo 'Use check, pilot or run' >&2; return 2 ;;
  esac
  if [[ ${2:-run} != check ]]; then
    local -x LIBERO_CONFIG_PATH
    LIBERO_CONFIG_PATH=$(_mt_libero_config) || return
  fi
  if [[ -n ${3:-} ]]; then models=("$3"); fi
  for model in "${models[@]}"; do
    _mt_ckpt "$model" >/dev/null || return
    base="$MT_ROOT/$t/${model}_xy05"
    if [[ $model == full && $(_mt_old "$t") != "$base" ]]; then
      echo "Reusing $(_mt_old "$t").json"; continue
    fi
    nice -n 10 "$LAB" -u -m eval.replay_pick_guidance --preferences-dir "$PREF" \
      --replay-input "$base.jsonl" "${options[@]}" --output "$base$suffix.json" || return
  done
}

mt_motion() {
  local t="$1" d="$MT_ROOT/$1" suite tid split requested rival label_file
  _mt_task "$t" || return
  "$LAB" -m eval.compare_pick_replays \
    --baseline "$(_mt_old "$t").json" --aligned "$d/aligned_xy05.json" \
    --evaluations "$d/full.json" "$d/aligned.json" --output "$d/motion.json"
}

# Stage 3. Start one model at a time in terminal A.
mt_serve() {
  local ckpt strength="${2:-5}"
  ckpt=$(_mt_ckpt "$1") || return
  PYTHONPATH="$PWD/openpi-cf/src:$PWD/openpi-cf/packages/openpi-client/src:$PYTHONPATH" \
    "$PY" -u -m pick_scorer.serve_guided --checkpoint-dir "$PI" --checkpoint "$ckpt" \
    --preferences-dir "$PREF" --axes xy --normalization unit --max-time 0.5 \
    --strength "$strength" --seed 7 --host 127.0.0.1 --port 8001
}

# Run one strength and one duration, serially. Optional task names follow the cap.
# mt_sweep 2                 all six tasks until first close
# mt_sweep 5 20 object09     only Object09, first 20 actions or first close
mt_sweep() {
  if (( $# == 0 )); then
    echo 'Usage: mt_sweep STRENGTH [MAX_STEPS [TASK ...]]' >&2
    return 2
  fi
  local strength="$1" cap="${2:-0}" t suite tid split requested rival label_file
  local -a tasks=("${@:3}")
  if (( ! ${#tasks[@]} )); then tasks=("${MT_TASKS[@]}"); fi
  for t in "${tasks[@]}"; do _mt_task "$t" || return; done
  local -x LIBERO_CONFIG_PATH
  LIBERO_CONFIG_PATH=$(_mt_libero_config) || return
  nice -n 10 "$LAB" -u -m eval.sweep_aligned --reference "$MT_ROOT" --checkpoint "$ALIGNED" \
    --strength "$strength" --max-steps "$cap" --tasks "${tasks[@]}"
}

mt_sweep_summary() {
  "$LAB" -m eval.sweep_aligned --reference "$MT_ROOT" --checkpoint "$ALIGNED" --tasks "${MT_TASKS[@]}"
}

# Run a single 5-state task batch in terminal B.
mt_online() {
  local model="$1" t="$2" start="${3:-25}" suite tid split requested rival label_file
  _mt_task "$t" || return
  _mt_ckpt "$model" >/dev/null || return
  local -x LIBERO_CONFIG_PATH
  LIBERO_CONFIG_PATH=$(_mt_libero_config) || return
  nice -n 10 "$LAB" -u -m eval.main_cf --args.host 127.0.0.1 --args.port 8001 \
    --args.task_suite_name "libero_cf_$suite" --args.starting_task_id "$tid" --args.num_tasks 1 \
    --args.init_state_start "$start" --args.num_trials_per_task 5 --args.guidance_arm paired \
    --args.guidance_stop first_close --args.replan_steps 5 --args.seed 7 \
    --args.expected_modality vision_language --args.low_load \
    --args.model_name "${MT_TAG}_${t}_$model"
}

mt_compare() {
  local t="$1" suite tid split requested rival label_file
  _mt_task "$t" || return
  "$LAB" -m eval.compare_online_scorers \
    --full "rollouts/${MT_TAG}_${t}_full" --aligned "rollouts/${MT_TAG}_${t}_aligned" \
    --full-checkpoint "$FULL" --aligned-checkpoint "$ALIGNED" --output "$MT_ROOT/$t/online.json"
}

mt_summary() {
  "$LAB" - "$MT_ROOT" "${MT_TASKS[@]}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def read(f):
    return json.loads(f.read_text()) if f.is_file() else {}
def fmt(x):
    return "-" if x is None else f"{x:+.3f}"
print("Task       Split       ValidWrong   Cos full/aligned   XY mm full/aligned    Correct base/full/aligned  n")
for t in sys.argv[2:]:
    d = root/t
    g = [read(d/(m+".json")).get("metrics",{}) for m in ("full","aligned")]
    wrong = [x.get("gradient_alignment",{}).get("by_collection_branch",{}).get("alternate",{}) for x in g]
    scope = read(d/"motion.json").get("results",{}).get("alternate",{}).get("label_valid",{})
    online = read(d/"online.json")
    cos = "/".join(fmt(x.get("mean_cosine")) for x in wrong)
    xy = "/".join(fmt(scope.get(k,{}).get("xy_gain_mm")) for k in ("baseline","aligned"))
    correct = "/".join(str(online.get("arms",{}).get(k,{}).get("correct","-")) for k in ("baseline","full","aligned"))
    print(f"{t:10} {g[0].get('split','-'):11} {wrong[0].get('pairs','-')!s:11} {cos:18} {xy:21} {correct:25} {online.get('initial_states','-')}")
PY
}
