# Source this file from the VLA-CF root. Each heavyweight stage has its own process.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  echo 'Use source pick_scorer/train6_diagnostics.bash' >&2
  exit 2
fi
source pick_scorer/cf19_layout.bash || return

_train6_stage() {
  _cf19_root || return
  local kind="$1" stage="$2" head
  shift 2
  local args=(--work-dir "$LROOT" --pi "$CF19_PI" "$@")
  echo "[$(date '+%F %T')] train6 $kind $stage $*"
  case "$stage" in
    score)
      if [[ "$kind" == direction ]]; then
        for head in aligned C_last; do
          echo "Scorer $head"
          _layout_openpi eval.train6_direction score --model "$head" "${args[@]}" || return
        done
      else
        _layout_openpi eval.train6_swap score "${args[@]}" || return
      fi
      ;;
    check|prepare|replay|summary)
      nice -n 10 "$CF19_LAB" -X faulthandler -u -m "eval.train6_$kind" "$stage" "${args[@]}" || return
      ;;
    *) echo 'Expected check, prepare, score, replay (direction only), summary or run.' >&2; return 2 ;;
  esac
}

_train6_dispatch() (
  set -o pipefail
  local kind="$1" command="${2:-run}" stage logfile
  shift
  if (( $# )); then shift; fi
  if [[ "$command" != run ]]; then
    _train6_stage "$kind" "$command" "$@"
    return
  fi
  _cf19_root || return
  local stages=(check prepare score)
  if [[ "$kind" == direction ]]; then stages+=(replay); fi
  mkdir -p "$LROOT/logs" || return
  logfile="$LROOT/logs/train6_${kind}_$(date +%Y%m%d_%H%M%S)_${BASHPID}.log"
  echo "Log $logfile"
  for stage in "${stages[@]}" summary; do
    _train6_stage "$kind" "$stage" "$@" 2>&1 | tee -a "$logfile" || {
      local rc=$?
      echo "[$(date '+%F %T')] Failed: train6_$kind $stage (exit $rc). Log $logfile" | tee -a "$logfile" >&2
      return "$rc"
    }
  done
)

train6_direction() { _train6_dispatch direction "$@"; }
train6_swap()      { _train6_dispatch swap "$@"; }

# Online diagnostics use one local server at a time and independent result trees.
_train6_online() (
  set -o pipefail
  local kind="$1"
  local module="eval.train6_$kind"
  if [[ "$kind" == dev_s7 ]]; then module=eval.cf19_dev_s7; fi
  shift
  _cf19_root || return
  local log="$LROOT/logs/train6_${kind}_$(date +%Y%m%d_%H%M%S)_${BASHPID}.log"
  mkdir -p "$LROOT/logs" || return
  echo "Log $log"
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m "$module" \
    --work-dir "$LROOT" --pi "$CF19_PI" --policy-python "$CF19_PY" --port "$CF19_PORT" "$@" \
    2>&1 | tee -a "$log"
)

train6_oracle()    { _train6_online oracle "$@"; }
train6_strengths() { _train6_online strengths "$@"; }
cf19_dev_s7()      { _train6_online dev_s7 "$@"; }
