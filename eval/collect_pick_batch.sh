#!/usr/bin/env bash
# One Ubuntu collector process per batch. Start the normal pi05 service separately.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ $# != 3 || ! $2 =~ ^(0|[1-9][0-9]*)$ || ! $3 =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "Usage: bash eval/collect_pick_batch.sh {object|ood|spatial} TASK_ID FIRST_INIT_ID" >&2
    exit 2
fi
case "$1" in
    object) max_steps=280 ;;
    ood|spatial) max_steps=220 ;;
    *) echo "Unknown suite: $1" >&2; exit 2 ;;
esac

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out="${PICK_BATCH_DIR:-datasets/libero_cf_pick/multi_pick_low_load}/$1"
mkdir -p "$out"
base="$out/task_${2}_init_${3}"
if [[ -e "$base.hdf5" ]]; then
    echo "Refusing to overwrite $base.hdf5. Inspect the existing batch first." >&2
    exit 1
fi

nice -n 10 python -u -X faulthandler eval/collect_pick_data.py \
    --args.host 127.0.0.1 --args.port 8000 --args.expected_modality vision_language \
    --args.task_suite_name "libero_cf_$1" --args.task_ids "$2" --args.max_steps "$max_steps" \
    --args.init_state_start "$3" --args.num_init_states 5 --args.repeats_per_init 2 \
    --args.seed 7 --args.replan_steps 5 --args.finish_query_after_pick --args.low_load \
    --args.output_path "$base.hdf5" 2>&1 | tee -a "$base.log"

# Encode sequentially after the simulator exits and the HDF5 file is closed.
nice -n 10 python -u eval/inspect_pick_data.py --args.hdf5_path "$base.hdf5" \
    --args.export_videos 2>&1 | tee -a "$base.log"
