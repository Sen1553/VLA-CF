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

# The dev sample size and the number of available Train6 states are independent.
_cf19_strengths_step() {
  local stage="$1" rc
  shift
  echo "========== $stage | $(date '+%F %T') =========="
  time "$@" || {
    rc=$?
    echo "[$(date '+%F %T')] Failed: $stage (exit $rc). Log $log" >&2
    return "$rc"
  }
}

_cf19_strengths_series() {
  local mode="$1" n="$2" s
  local py=(nice -n 10 "$CF19_LAB" -X faulthandler -u -m)
  local dev=("${py[@]}" eval.cf19_dev_strengths --work-dir "$LROOT" --n "$n")
  local phases=("${py[@]}" eval.train6_s7_metrics --work-dir "$LROOT" --n 5)
  if [[ $mode != summary ]]; then
    if [[ $mode != phases ]]; then
      _cf19_strengths_step 'Check dev S7' cf19_dev_s7 --n "$n" --dry-run || return
      _cf19_strengths_step 'Check dev S3/S5/S7' "${dev[@]}" --dry-run || return
    fi
    if [[ $mode != dev ]]; then
      for s in 3 5 7; do
        _cf19_strengths_step "Check Train6 S$s" train6_direction check --strength "$s" --n 5 || return
      done
    fi
    if [[ $mode == check ]]; then echo 'Preflight complete.'; return 0; fi
  fi
  if [[ $mode != phases ]]; then
    if [[ $mode != summary ]]; then
      _cf19_strengths_step 'Dev C-last S5' layout_s5 --n "$n" || return
      _cf19_strengths_step 'Dev Aligned and C-last S7' cf19_dev_s7 --n "$n" || return
    fi
    _cf19_strengths_step 'Report dev S3/S5/S7' "${dev[@]}" || return
  fi
  if [[ $mode != dev ]]; then
    if [[ $mode != summary ]]; then
      for s in 3 5 7; do
        _cf19_strengths_step "Train6 all queries S$s" train6_direction run --strength "$s" --n 5 || return
      done
    fi
    _cf19_strengths_step 'Report Train6 S3/S5/S7' "${phases[@]}" || return
  fi
  echo "[$(date '+%F %T')] Completed $mode. Log $log"
}

cf19_strengths() (
  set -o pipefail
  _cf19_root || return
  local mode="${1:-run}" n=10 log
  if (( $# )); then shift; fi
  if (( $# == 2 )) && [[ $1 == --n ]]; then n="$2"; shift 2; fi
  if (( $# )) || [[ ! $mode =~ ^(check|run|dev|phases|summary)$ || ! $n =~ ^(5|10|15|20|25|30|35|40|45|50)$ ]]; then
    echo "Usage: cf19_strengths {check|run|dev|phases|summary} [--n 10] (n applies to dev only)" >&2
    return 2
  fi
  mkdir -p "$LROOT/logs" || return
  log="$LROOT/logs/cf19_strengths_${mode}_$(date +%Y%m%d_%H%M%S)_${BASHPID}.log"
  echo "Log $log"
  _cf19_strengths_series "$mode" "$n" 2>&1 | tee -a "$log"
)
