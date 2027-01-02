# Source from the repository root. Each function is a separate stage.
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  echo 'Run source pick_scorer/cf19_layout.bash in this shell.' >&2
  exit 2
fi
source pick_scorer/cf19_commands.bash || return
LROOT="${CF19_LAYOUT_ROOT:-$CF19_RUN/layout_xy_v1}"
LJ="$CF19_RUN/jacobian_xy_r005_seed7"
LLABELS="$LROOT/trainval_xy_rivals.npz"
LFEAT="$LROOT/layout_pi05.hdf5"

_layout_stage() {
  _cf19_root || return
  local command="$1" mode="${2:-}"
  case "$mode" in
    pilot|full) shift 2 ;;
    *) echo 'Choose pilot or full.' >&2; return 2 ;;
  esac
  local flags=()
  if [[ "$command" == plan ]]; then
    flags=(--mode "$mode" --preferences-dir "$CF19_PREF" --jacobian-dir "$LJ")
  fi
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.build_layout_aug "$command" \
    --work-dir "$LROOT/$mode" "${flags[@]}" "$@"
}
layout_plan()    { _layout_stage plan "$@"; }
layout_replay()  { _layout_stage replay "$@"; }
layout_summary() { _layout_stage summary "$@"; }

layout_labels() {
  _cf19_root || return
  nice -n 10 "$CF19_LAB" -u -m pick_scorer.build_gradient_labels \
    --work-dir "$LJ" --preferences-dir "$CF19_PREF" --splits train validation \
    --method full --phase approach --min-distance-mm 0 --xyz-limit 1 \
    --include-distractors --output "$LLABELS"
}
_layout_openpi() {
  _cf19_root || return
  [[ -d "$CF19_PI/params" ]] || { echo "Missing CF19_PI/params in $CF19_PI" >&2; return 1; }
  PYTHONPATH="$CF19_ROOT/openpi-cf/src:$CF19_ROOT/openpi-cf/packages/openpi-client/src:$PYTHONPATH" \
    nice -n 10 "$CF19_PY" -X faulthandler -u -m "$@"
}
layout_export() {
  _layout_openpi pick_scorer.layout_features --work-dir "$LROOT/full" \
    --preferences-dir "$CF19_PREF" --features "$CF19_FEAT" \
    --checkpoint-dir "$CF19_PI" --output "$LFEAT"
}
layout_train() {
  _cf19_root || return
  local arm="${1:-}"
  local features=(--layout-features "$LFEAT" --layout-groups 1 --layout-fraction 0.25)
  local rival=(--distractor-rho 0.5)
  local extra
  case "$arm" in
    A) extra=("${features[@]}") ;;
    B) extra=("${rival[@]}") ;;
    C) extra=("${features[@]}" "${rival[@]}") ;;
    *) echo 'Choose A, B or C. The original Aligned checkpoint is reused.' >&2; return 2 ;;
  esac
  shift
  nice -n 10 "$CF19_PY" -u -m pick_scorer.train \
    --preferences-dir "$CF19_PREF" --features "$CF19_FEAT" --output-dir "$LROOT/$arm" \
    --action-mode full --state-mode none --width 128 --heads 4 --layers 2 \
    --batch-size 16 --learning-rate 1e-4 --epochs 30 --selection preference --patience 8 --seed 7 \
    --gradient-labels "$LLABELS" --gradient-weight 0.1 --gradient-eps 1e-6 "${extra[@]}" "$@"
}
layout_eval() {
  _cf19_root || return
  local arm="${1:-}" ckpt
  case "$arm" in
    base) ckpt="$CF19_ALIGNED" ;;
    A|B|C) ckpt="$LROOT/$arm/best.npz" ;;
    C_last) ckpt="$LROOT/C/last.npz" ;;
    *) echo 'Choose base, A, B, C or C_last.' >&2; return 2 ;;
  esac
  nice -n 10 "$CF19_PY" -u -m pick_scorer.evaluate --preferences-dir "$CF19_PREF" \
    --features "$CF19_FEAT" --gradient-labels "$LLABELS" --include-distractors \
    --checkpoint "$ckpt" --split validation --output "$LROOT/val_$arm.json"
}
layout_probe() {
  _layout_openpi eval.cf19_layout_probe --pi "$CF19_PI" --work-dir "$LROOT" "$@"
}
_layout_online() {
  _cf19_root || return
  local strength="$1"
  shift
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_layout_online \
    --work-dir "$LROOT" --pi "$CF19_PI" --policy-python "$CF19_PY" --port "$CF19_PORT" "$@" --strength "$strength"
}
layout_s3() { _layout_online 3 "$@"; }
layout_s5() { _layout_online 5 "$@"; }

# Six training tasks only. Independent of the dev/test schedulers.
layout_train6() {
  _cf19_root || return
  nice -n 10 "$CF19_LAB" -X faulthandler -u -m eval.cf19_train_probe \
    --work-dir "$LROOT" --pi "$CF19_PI" --policy-python "$CF19_PY" --port "$CF19_PORT" "$@"
}
