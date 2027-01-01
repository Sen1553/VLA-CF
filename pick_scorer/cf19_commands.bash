# Source in an Ubuntu Bash shell at the VLA-CF repository root. No work starts on source.
if [ -z "${BASH_VERSION:-}" ]; then
  echo 'Please use Bash.' >&2
  return 2 2>/dev/null || exit 2
fi
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  echo 'Run source pick_scorer/cf19_commands.bash in this shell.' >&2
  exit 2
fi
if [[ ! -f eval/cf19_split.csv || ! -f pick_scorer/serve_guided.py ]]; then
  echo 'Source this file from the VLA-CF repository root.' >&2
  return 2
fi
CF19_ROOT="$PWD"
CF19_RAW="$PWD/datasets/libero_cf_pick/cf19_v1"
CF19_H="$CF19_RAW/hybrid_v3_e2_l1"
CF19_RUN="$PWD/outputs/pick_scorer/cf19_v1_e2_l1"
CF19_PREF="$CF19_H/combined_limited"
CF19_FEAT="${CF19_FEAT:-$CF19_H/combined_limited_pi05_grid8.hdf5}"
CF19_LABELS="$CF19_RUN/jacobian_xy_r005_seed7/labels_xy_full_approach_trainval.npz"
CF19_FULL="$CF19_RUN/full_seed7/best.npz"
CF19_ALIGNED="$CF19_RUN/aligned_xy_full_approach_w010_seed7/best.npz"
CF19_PY="$PWD/openpi-cf/.venv/bin/python"
CF19_LAB="$PWD/libero-cf-3820/bin/python"
CF19_PI="${CF19_PI:-${PI:-$HOME/.cache/openpi/openpi-assets/checkpoints/pi05_libero}}"
CF19_PORT="${CF19_PORT:-8019}"
CF19_EXP="$CF19_RUN/${CF19_TAG:-validation_v1}"
CF19_R="$CF19_EXP/replay"
CF19_O="$CF19_EXP/online"
export LIBERO_CONFIG_PATH="$CF19_RAW/libero_config"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:---xla_gpu_enable_triton_gemm=false}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

_cf19_root() {
  [[ "$PWD" == "$CF19_ROOT" ]] || { echo "Please cd to $CF19_ROOT" >&2; return 1; }
}

cf19_check() {
  _cf19_root || return
  local path
  for path in "$CF19_PY" "$CF19_LAB" "$CF19_PREF/manifest.json" "$CF19_FEAT" \
              "$CF19_LABELS" "$CF19_FULL" "$CF19_ALIGNED" "$LIBERO_CONFIG_PATH/config.yaml"; do
    [[ -r "$path" ]] || { echo "Missing file $path" >&2; return 1; }
  done
  "$CF19_LAB" - "$LIBERO_CONFIG_PATH/config.yaml" "$CF19_FULL" "$CF19_ALIGNED" "$CF19_PREF" <<'PY' || return
from pathlib import Path
import sys
import yaml
from eval import cf19_online as c
from eval import cf19_replay
from eval.online_pick_guidance import OnlineEpisode
if "initial_observation_sha256" not in OnlineEpisode.begin.__code__.co_names:
    raise SystemExit("Update eval/online_pick_guidance.py before running")
cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf8"))
for key, name in (("bddl_files","bddl_files"), ("init_states","init_files"), ("assets","assets"), ("conditions","conditions")):
    folder = c.LIB / name
    if not folder.is_dir() or Path(cfg[key]).resolve() != folder.resolve():
        raise SystemExit("Check LIBERO config for " + key + ", expected " + str(folder.resolve()))
models, fp = c.checkpoints(dict(zip(c.MODELS, map(Path, sys.argv[2:4]))))
if fp != c.preference_fingerprint(sys.argv[4]):
    raise SystemExit("Wrong preference indices")
print("Checked tasks:", len(c.catalog()), "epochs:", {k:m["epoch"] for k,m in models.items()})
PY
  "$CF19_PY" -c 'from eval import cf19_replay; from pick_scorer.inference import PickScorer' || return
  echo "Output $CF19_EXP"
  echo "Policy $CF19_PI"
  if [[ ! -d "$CF19_PI/params" ]]; then
    echo 'Set CF19_PI to the local pi05_libero checkpoint directory before online runs.' >&2
  fi
  df -h "$CF19_RUN" "$PWD"
}

cf19_export() {
  _cf19_root || return
  nice -n 10 "$CF19_PY" -u -m eval.cf19_replay export --work-dir "$CF19_R" \
    --preferences-dir "$CF19_PREF" --features "$CF19_FEAT" --gradient-labels "$CF19_LABELS" \
    --full "$CF19_FULL" --aligned "$CF19_ALIGNED" --expected-count 1114 \
    --step-norm 0.05 --seed 7 "$@"
}

_cf19_replay_cmd() {
  _cf19_root || return
  local action="$1"
  shift
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_replay "$action" --work-dir "$CF19_R" "$@"
}
cf19_replay_check() { _cf19_replay_cmd check "$@"; }
cf19_replay() { _cf19_replay_cmd replay "$@"; }
cf19_motion() { _cf19_replay_cmd summary "$@"; }

cf19_replay_all() {
  _cf19_root || return
  local tasks t
  tasks=$("$CF19_LAB" -c 'from eval.cf19_replay import _load; import sys; from pathlib import Path
plan, _ = _load(Path(sys.argv[1]))
print(" ".join(sorted({r["task"] for r in plan["rows"]})))' "$CF19_R") || return
  [[ -n "$tasks" ]] || return 1
  for t in $tasks; do
    echo "Replaying $t"
    cf19_replay --task "$t" "$@" || { echo "Stopped during $t" >&2; return 1; }
  done
}

_cf19_online_cmd() {
  _cf19_root || return
  local action="$1"
  shift
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_online "$action" --work-dir "$CF19_O" "$@"
}
cf19_plan() {
  _cf19_online_cmd plan --preferences-dir "$CF19_PREF" --full "$CF19_FULL" --aligned "$CF19_ALIGNED" "$@"
}
_cf19_rollouts() {
  local stage="$1"
  shift
  _cf19_online_cmd run --split "$stage" --policy-python "$CF19_PY" --pi "$CF19_PI" --port "$CF19_PORT" "$@"
}
cf19_dev() { _cf19_rollouts dev "$@"; }
s5_probe() {
  _cf19_root || return
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_s5_probe \
    --pi "$CF19_PI" --policy-python "$CF19_PY" --port "$CF19_PORT" "$@"
}
object02_axes() {
  _cf19_root || return
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.object02_axes \
    --pi "$CF19_PI" --policy-python "$CF19_PY" --port "$CF19_PORT" "$@"
}
object02_gradients() {
  _cf19_root || return
  local stage="${1:-run}"
  if (( $# )); then shift; fi
  case "$stage" in
    run) object02_gradients prepare "$@" && object02_gradients score "$@" ;;
    score)
      PYTHONPATH="$CF19_ROOT/openpi-cf/src:$CF19_ROOT/openpi-cf/packages/openpi-client/src:$PYTHONPATH" \
        nice -n 10 "$CF19_PY" -X faulthandler -u -m eval.object02_gradients score --pi "$CF19_PI" "$@" ;;
    check|prepare|summary)
      nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.object02_gradients "$stage" --pi "$CF19_PI" "$@" ;;
    *) echo 'Use object02_gradients check|prepare|score|run|summary [--n 5|50]' >&2; return 2 ;;
  esac
}
_cf19_diagnostic() {
  _cf19_root || return
  local experiment="$1" stage="${2:-run}"
  shift
  if (( $# )); then shift; fi
  case "$stage" in
    run)
      _cf19_diagnostic "$experiment" prepare "$@" && _cf19_diagnostic "$experiment" score "$@" ;;
    score)
      PYTHONPATH="$CF19_ROOT/openpi-cf/src:$CF19_ROOT/openpi-cf/packages/openpi-client/src:$PYTHONPATH" \
        nice -n 10 "$CF19_PY" -X faulthandler -u -m eval.cf19_dev_gradients "$experiment" score --pi "$CF19_PI" "$@" ;;
    check|prepare|summary)
      nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_dev_gradients "$experiment" "$stage" --pi "$CF19_PI" "$@" ;;
    *) echo 'Use check, prepare, score, run or summary followed by --n N' >&2; return 2 ;;
  esac
}
object02_swap() { _cf19_diagnostic swap "$@"; }
cf19_gradients() { _cf19_diagnostic dev "$@"; }
cf19_select() { _cf19_online_cmd select; }
cf19_test() { _cf19_rollouts test "$@"; }
cf19_summary() { _cf19_online_cmd summary; }
