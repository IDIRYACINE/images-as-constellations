#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# The revision experiments of the paper (156 runs):
#
#   ./ijist_revision.sh                 # all 156 runs, in order (mlp, hyptop, dermac)
#   ./ijist_revision.sh mlp             # only reviewer comment 2: the 75 MLP-head runs
#   ./ijist_revision.sh hyptop          # only reviewer comment 8: the 21 missing hyp runs
#   ./ijist_revision.sh dermac          # only reviewer comment 4: the 60 lesion-grouped runs
#   DRY_RUN=1 ./ijist_revision.sh       # print the job list (156 lines) and stop
#   PREFLIGHT_ONLY=1 ./ijist_revision.sh  # run every check, train nothing, say what is missing
#   KEEP_GOING=1 ./ijist_revision.sh    # do not stop the queue on a failed run
#
# The three jobs:
#
#   mlp     (comment 2) hys_<bb>_mlp: the SAME stride-8 pretrained stem as hys_<bb>_cellgnn, with
#           the star-graph network replaced by a parameter-matched pooling+MLP head. Without it
#           the reviewer cannot tell whether the gain comes from the graph network or merely from
#           truncating the backbone. 5 datasets x 3 backbones x 5 seeds = 75.
#
#   hyptop  (comment 8) the reviewer asks for hys_cellgnn AND hyp_cellgnn per backbone on all
#           five datasets, but hyp_cellgnn was never finished on the two held-out ones: organs
#           has seeds 42 and 123, pneumonia only seed 42. The missing seeds, 21 runs, so that
#           every cell of that table rests on the same five seeds.
#
#   dermac  (comment 4) the official DermaMNIST split leaks lesions across train/test, so the
#           headline comparison is repeated on the lesion-grouped split (DermaMNIST-C, Abhishek
#           et al., Sci Data 12:196, 2025). 4 arms x 3 backbones x 5 seeds = 60.
#
# FIVE seeds (42 123 456 789 1337): these runs are paired
# backbone-by-backbone and seed-by-seed against the finished 5-seed sweeps of the paper.
#
# Output root is ./output/train/revision. To merge: copy output/train/revision/<ds>/* into
# output/train/constellation/<ds>/ (creating derma_c/), then rerun tools/constellation_table.py.
#
# Prerequisites (the script refuses to start without them):
#   mlp     hys_<bb>_mlp registered in src/models/hybrid/net.py, parameters within 3% of
#           hys_<bb>_cellgnn, asserted in tools/hybrid_check.py
#   dermac  data/dermamnist_c_224/{train,val,test} built from the corrected split, and "derma_c"
#           added to DATASETS in tools/constellation_table.py (and tools/constellation_paper.py)
#
# Protocol is the paper's, unchanged: configs/constellation_<ds>.yml (AdamW 1e-3, cosine to 1e-6,
# 3-epoch warmup, 60 epochs, batch 32, fp32, clip 1, GPU augmentation), model_best by val AUC,
# then test and val of that checkpoint. derma_c trains with the derma config; retina_graham with
# the retina config and the linear-grade loss, as in the paper.
# Per-image y_true/y_pred/y_prob land in <run>_<split>/confusion_matrix.csv, which is what the
# bootstrap confidence intervals of comment 6 are computed from.
#
# Knobs: SEEDS  BACKBONES  ROOT  DATA_ROOT  AUG_DEVICE  WORKERS/EVAL_WORKERS  EXTRA  PYTHON
#        SKIP_CHECK=1 (skip the CPU preflight)  DRY_RUN=1  KEEP_GOING=1
# Finished runs are skipped; an interrupted one resumes from last.pth.tar.
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

JOB="${1:-all}"
case "$JOB" in all|mlp|dermac|hyptop) ;; *) echo "usage: ijist_revision.sh [all|mlp|dermac|hyptop]" >&2; exit 1 ;; esac

if [ -z "${PYTHON:-}" ]; then   # repo venv (macOS/Linux, then Windows), else the active python
  for P in venv/bin/python venv/Scripts/python.exe .venv/bin/python .venv/Scripts/python.exe; do
    [ -x "$P" ] && { PYTHON="$P"; break; }
  done
  PYTHON="${PYTHON:-python}"
fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

SEEDS="${SEEDS:-42 123 456 789 1337}"
BACKBONES="${BACKBONES:-shf05 sqz11 mnv3s}"
DATA_ROOT="${DATA_ROOT:-./data}"
AUG_DEVICE="${AUG_DEVICE:-gpu}"
WORKERS="${WORKERS:-1}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
ROOT="${ROOT:-./output/train/revision}"
read -ra EXTRA <<< "${EXTRA:-}"

MLP_DATASETS="${MLP_DATASETS:-breast retina_graham derma organs pneumonia}"
MLP_ARMS="hys_mlp"
DERMAC_DATASET="derma_c"
DERMAC_ARMS="${DERMAC_ARMS:-none hys_cellgnn hys_cellgnn_coarse hys_mlp}"
# hyptop: hyp_cellgnn was never finished on the two held-out datasets -- organs has seeds 42 and
# 123 only and pneumonia seed 42 only, so 6 of the 15 cells the reviewer's table needs rest on
# one or two seeds. These are the missing (dataset, seed) pairs.
HYPTOP_ORGANS_SEEDS="${HYPTOP_ORGANS_SEEDS:-456 789 1337}"
HYPTOP_PNEUMONIA_SEEDS="${HYPTOP_PNEUMONIA_SEEDS:-123 456 789 1337}"

# dataset -> data dir, config, loss
ds_spec() {
  local D="$1"
  case "$D" in
    breast)        DDIR="${DATA_ROOT}/${BREAST_DIR:-breastmnist_224}";        CFG=breast;    LOSS=ce ;;
    derma)         DDIR="${DATA_ROOT}/${DERMA_DIR:-dermamnist_224}";          CFG=derma;     LOSS=ce ;;
    derma_c)       DDIR="${DATA_ROOT}/${DERMA_C_DIR:-dermamnist_c_224}";      CFG=derma;     LOSS=ce ;;
    organs)        DDIR="${DATA_ROOT}/${ORGANS_DIR:-organsmnist_224}";        CFG=organs;    LOSS=ce ;;
    pneumonia)     DDIR="${DATA_ROOT}/${PNEUMONIA_DIR:-pneumoniamnist_224}";  CFG=pneumonia; LOSS=ce ;;
    retina_graham) DDIR="${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}_graham"; CFG=retina;    LOSS=ce_lin ;;
    *) return 1 ;;
  esac
}

# arm (+ BB) -> model name, experiment suffix
arm_spec() {
  local A="$1" BB="$2"
  case "$A" in
    none)                                 MODEL="sr_${BB}";          EXPSUF="sr_${BB}_none" ;;
    hys_mlp|hys_cellgnn|hys_cellgnn_coarse) MODEL="hys_${BB}_${A#hys_}"; EXPSUF="hys_${BB}_${A#hys_}" ;;
    hyp_cellgnn)                          MODEL="hyp_${BB}_cellgnn";  EXPSUF="hyp_${BB}_cellgnn" ;;
    *) return 1 ;;
  esac
}

# ---- build the job list: dataset arm backbone seed, seeds outermost (a full sweep per seed)
JOBS=()
add_jobs() {   # dataset arms...
  local D="$1"; shift
  local S BB A
  for S in $SEEDS; do for BB in $BACKBONES; do for A in "$@"; do
    JOBS+=("$D $A $BB $S")
  done; done; done
}
add_hyptop() {
  local S BB
  for S in $HYPTOP_ORGANS_SEEDS; do for BB in $BACKBONES; do JOBS+=("organs hyp_cellgnn $BB $S"); done; done
  for S in $HYPTOP_PNEUMONIA_SEEDS; do for BB in $BACKBONES; do JOBS+=("pneumonia hyp_cellgnn $BB $S"); done; done
}
case "$JOB" in
  all)    for D in $MLP_DATASETS; do add_jobs "$D" $MLP_ARMS; done
          add_hyptop
          add_jobs "$DERMAC_DATASET" $DERMAC_ARMS ;;
  mlp)    for D in $MLP_DATASETS; do add_jobs "$D" $MLP_ARMS; done ;;
  hyptop) add_hyptop ;;
  dermac) add_jobs "$DERMAC_DATASET" $DERMAC_ARMS ;;
esac
TOTAL="${#JOBS[@]}"

# ---- preflight
NEED_MLP=0; NEED_DERMAC=0
case "$JOB" in all) NEED_MLP=1; NEED_DERMAC=1 ;; mlp) NEED_MLP=1 ;; dermac) NEED_DERMAC=1 ;; esac

FAIL=0
MISSING=""
DS_READY=""
DS_BAD=""
for J in "${JOBS[@]}"; do
  set -- $J
  ds_spec "$1" || { echo "unknown dataset $1" >&2; exit 1; }
  arm_spec "$2" shf05 || { echo "unknown arm $2" >&2; exit 1; }
  [ -f "configs/constellation_${CFG}.yml" ] || { echo "missing configs/constellation_${CFG}.yml" >&2; FAIL=1; }
  [ -d "$DDIR" ] || case " $MISSING " in
    *" $1 "*) ;;
    *) MISSING="$MISSING $1"; echo "note: $DDIR is not here yet; when $1's runs come up it is built if this script can build it (derma_c, retina_graham), otherwise those runs are skipped" ;;
  esac
done
MISSING=""

# A dataset that is not on this machine is built when its first run comes up, rather than before
# the queue starts, so training begins immediately and a long download only delays the jobs that
# need it: derma_c from the published corrected archive, retina_graham from the plain retina
# images exactly as constellation.sh builds it. A dataset that cannot be built takes its own jobs
# out of the queue and leaves the rest to run.
ensure_ds() {   # dataset -> 0 if usable, 1 if not
  local D="$1"
  case " $DS_BAD " in *" $D "*) return 1 ;; esac
  case " $DS_READY " in *" $D "*) return 0 ;; esac
  ds_spec "$D"
  if [ ! -d "$DDIR" ]; then
    case "$D" in
      derma_c)
        echo "== $DDIR is missing: building it now (tools/prepare_dermamnist_c.py, downloads 1.1 GB)"
        $PYTHON tools/prepare_dermamnist_c.py || echo "derma_c build failed" >&2 ;;
      retina_graham)
        echo "== $DDIR is missing: building it now (tools/graham_preprocess.py)"
        $PYTHON tools/graham_preprocess.py "${DDIR%_graham}" "$DDIR" || echo "graham build failed" >&2 ;;
      *)
        echo "cannot build $D here: put the dataset in $DDIR" >&2 ;;
    esac
  fi
  if [ -d "$DDIR" ]; then
    DS_READY="$DS_READY $D"
    return 0
  fi
  DS_BAD="$DS_BAD $D"
  MISSING="$MISSING $D"
  echo "SKIPPING every $D run: $DDIR is not available" >&2
  return 1
}
if [ "$NEED_MLP" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  for BB in $BACKBONES; do
    $PYTHON - "$BB" <<'PY' || { echo "hys_<bb>_mlp is not registered yet:" >&2; FAIL=1; break; }
import sys, os
sys.path.insert(0, "src")
import timm, models.hybrid.net  # noqa: F401
name = f"hys_{sys.argv[1]}_mlp"
assert name in timm.list_models(), name
PY
  done
fi
if [ "$NEED_DERMAC" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  grep -q '"derma_c"' tools/constellation_table.py \
    || echo "WARNING: derma_c is not in DATASETS in tools/constellation_table.py; its runs will train but not be tabulated" >&2
fi
[ "$FAIL" = 0 ] || exit 1
if [ "${SKIP_CHECK:-0}" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== preflight: tools/hybrid_check.py (CPU)"
  $PYTHON tools/hybrid_check.py || { echo "preflight failed" >&2; exit 1; }
fi
if [ "${PREFLIGHT_ONLY:-0}" = 1 ]; then
  echo "== preflight passed for '$JOB' ($TOTAL runs); nothing trained (PREFLIGHT_ONLY=1)"
  exit 0
fi

run_one() {   # dataset arm backbone seed index
  local DS="$1" ARM="$2" BB="$3" SEED="$4" IDX="$5"
  [ "${DRY_RUN:-0}" = 1 ] || ensure_ds "$DS" || { SKIPPED=$(( SKIPPED + 1 )); return 0; }
  ds_spec "$DS"; arm_spec "$ARM" "$BB"
  local OUT="${ROOT}/${DS}" EXP="${DS}_${EXPSUF}_s${SEED}"
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "[${IDX}/${TOTAL}] SKIP (done): ${DS}/$EXP"; return 0
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[${IDX}/${TOTAL}] DRY ${DS}/$EXP  model=$MODEL cfg=constellation_${CFG}.yml loss=$LOSS"
    return 0
  fi
  rm -rf "${OUT}/${EXP}_test" "${OUT}/${EXP}_val"
  mkdir -p "$OUT"
  local RESUME=()
  [ -f "${OUT}/${EXP}/last.pth.tar" ] && RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")
  local T0; T0=$(date +%s)
  echo "[${IDX}/${TOTAL}] == train ${DS}/$EXP  [model $MODEL]"
  $PYTHON src/drivers/vision/main_starstem.py "$DDIR" \
    --config "configs/constellation_${CFG}.yml" --output "$OUT" --experiment "$EXP" \
    --model "$MODEL" --loss-name "$LOSS" --seed "$SEED" \
    --workers "$WORKERS" --val-workers "$EVAL_WORKERS" --aug-device "$AUG_DEVICE" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    --final-eval test,val --save-best-at-end \
    ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"} \
    || { echo "train failed: $EXP" >&2; return 1; }
  [ -f "${OUT}/${EXP}/model_best.pth.tar" ] || { echo "no model_best for $EXP" >&2; return 1; }
  rm -f "${OUT}/${EXP}"/checkpoint-*.pth.tar "${OUT}/${EXP}/last.pth.tar"
  mkdir -p "$ROOT"
  echo "${DS} $(( $(date +%s) - T0 )) $EXP" >> "${ROOT}/timing.log"
}

echo "== IJIST revision: $JOB, $TOTAL runs, seeds [$SEEDS], root $ROOT"
FAILED=0; I=0; SKIPPED=0
for J in "${JOBS[@]}"; do
  I=$(( I + 1 ))
  set -- $J
  run_one "$1" "$2" "$3" "$4" "$I" || {
    FAILED=$(( FAILED + 1 ))
    [ "${KEEP_GOING:-0}" = 1 ] || { echo "stopped at job $I/$TOTAL (KEEP_GOING=1 to continue)" >&2; exit 1; }
  }
done

[ "${DRY_RUN:-0}" = 1 ] && exit 0
$PYTHON tools/constellation_table.py --root "$ROOT"
echo "== done: $(( TOTAL - FAILED - SKIPPED ))/$TOTAL runs, $FAILED failed, $SKIPPED skipped; "\
"table at ${ROOT}/summary.txt"
if [ -n "$MISSING" ]; then
  echo "== NOT RUN, dataset unavailable on this machine:$MISSING"
  echo "   fix that, then rerun this script; finished runs are skipped, so nothing repeats"
fi
[ "$FAILED" = 0 ] || exit 1
