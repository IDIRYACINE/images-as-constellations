#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Hybrids of an ImageNet-pretrained CNN and a star-graph network (models/hybrid/net.py), beside
# the CNN arms of constellation.sh and the graph nets of stargraph.sh. One dataset per call; you
# name the backbones.
#
#   ./hybrid.sh derma shf05 sqz11 mnv3s       # the three default arms, seeds 42 123 456
#   ARMS=hys_cellgnn ./hybrid.sh breast shf05 # one arm
#   DRY_RUN=1 ./hybrid.sh retina_graham shf05 # print the job list and stop
#
# Arms (default ARMS="hys_cellgnn hys_cellgnn_scratch hyp_cellgnn"; any star kind works in place
# of cellgnn: gnn cellgnn hgnn gnn_noedge gnn_flat):
#   hys_<kind>          SERIAL: the pretrained backbone up to stride 8 gives the level-0 star
#                       features (in place of the raw 8x8 block), star_<kind> does the rest
#   hys_<kind>_scratch  the same network with a random stem (--no-pretrained): what the ImageNet
#                       filters add to the star graph
#   hyp_<kind>          PARALLEL: full pretrained CNN + star_<kind> on the same image, logits
#                       summed, GNN head zero at init -- step 0 is the plain pretrained model
#   hys_cellgnn48       hys_cellgnn at width 48 (the cost control of hys_cellgnn_coarse)
#   hys_cellgnn_coarse  hys_cellgnn with the graph on the 14x14 and 7x7 levels only, the 28x28
#                       stem stars pooled up into them (models/hybrid/coarse.py)
#
# The bar: the pretrained image (constellation.sh's none, paired by backbone and seed) and the
# scratch graph net (stargraph.sh's star_<kind>).
#
# Knobs (environment): SEEDS="42 123 456"  AUG_DEVICE=gpu|cpu (default gpu)
#   EXTRA="..." extra trainer flags
#   WORKERS / EVAL_WORKERS (default 1 / 1: these models hold a CNN and a graph net, so the loader
#   side is kept small to avoid running out of host memory)
#   PYTHON (default venv/bin/python, venv/Scripts/python.exe on Windows, else python)
#   SKIP_CHECK=1 skip the CPU preflight (tools/hybrid_check.py)
#
# Protocol: configs/constellation_<dataset>.yml (AdamW 1e-3 cosine, 60 epochs, batch 32, the
# geometric augmentation of constellation.sh, one learning rate for both parts), model_best by val
# AUC, then test and val of it.
# Runs:  output/train/constellation/<dataset>/<dataset>_<hys|hyp>_<bb>_<kind>[_scratch]_s<seed>{,_test,_val}
# Finished runs are skipped; an interrupted one resumes from last.pth.tar.
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

usage() { echo "usage: hybrid.sh breast|retina|retina_graham|derma|organs|pneumonia <shf05|sqz11|mnv3s>..." >&2; exit 1; }
[ "$#" -ge 2 ] || usage
DS="$1"; shift
BACKBONES="$*"

if [ -z "${PYTHON:-}" ]; then   # repo venv (macOS/Linux, then Windows), else the active python
  for P in venv/bin/python venv/Scripts/python.exe; do [ -x "$P" ] && { PYTHON="$P"; break; }; done
  PYTHON="${PYTHON:-python}"
fi
# One OpenBLAS thread per process: on Windows every spawned loader worker imports numpy, and
# OpenBLAS commits buffers per core at import -- with the persistent train workers alive, the
# final-eval workers on organs ran out of commit memory ("OpenBLAS error: Memory allocation").
# Torch does the training maths, so nothing measured changes.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
ARMS="${ARMS:-hys_cellgnn hys_cellgnn_scratch hyp_cellgnn}"
SEEDS="${SEEDS:-42 123 456}"
DATA_ROOT="${DATA_ROOT:-./data}"
AUG_DEVICE="${AUG_DEVICE:-gpu}"
WORKERS="${WORKERS:-1}"
EVAL_WORKERS="${EVAL_WORKERS:-1}"
ROOT="${ROOT:-./output/train/constellation}"
read -ra EXTRA <<< "${EXTRA:-}"

case "$DS" in
  breast) DDIR="${DATA_ROOT}/${BREAST_DIR:-breastmnist_224}" ;;
  retina) DDIR="${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}" ;;
  derma)  DDIR="${DATA_ROOT}/${DERMA_DIR:-dermamnist_224}" ;;
  organs) DDIR="${DATA_ROOT}/${ORGANS_DIR:-organsmnist_224}" ;;
  pneumonia) DDIR="${DATA_ROOT}/${PNEUMONIA_DIR:-pneumoniamnist_224}" ;;
  retina_graham) DDIR="${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}_graham" ;;
  *) usage ;;
esac
CFG_DS="${DS%_graham}"            # retina_graham trains with the retina config
# retina_graham: the ordinal protocol -- Graham-preprocessed fundus and the linear-grade loss ce_lin
[ "$DS" = retina_graham ] && LOSS="${LOSS:-ce_lin}" || LOSS="${LOSS:-ce}"
if [ ! -d "$DDIR" ] && [ "$DS" = retina_graham ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== building $DDIR (tools/graham_preprocess.py)"
  $PYTHON tools/graham_preprocess.py "${DDIR%_graham}" "$DDIR" || { echo "graham build failed" >&2; exit 1; }
fi
for BB in $BACKBONES; do case "$BB" in shf05|sqz11|mnv3s) ;; *) echo "unknown backbone $BB" >&2; usage ;; esac; done

# arm -> MODEL (needs BB), NOPT
arm_spec() {
  local A="$1"
  NOPT=()
  case "$A" in hys_*_scratch) NOPT=(--no-pretrained); A="${A%_scratch}" ;; esac
  case "$A" in
    hys_gnn|hys_cellgnn|hys_cellgnn48|hys_cellgnn_coarse|hys_mlp|hys_hgnn|hys_gnn_noedge|hys_gnn_flat|hyp_gnn|hyp_cellgnn|hyp_hgnn|hyp_gnn_noedge|hyp_gnn_flat) ;;
    *) return 1 ;;
  esac
  MODEL="${A%%_*}_${BB}_${A#*_}"
}

# ---- preflight
[ -d "$DDIR" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing dataset dir $DDIR" >&2; exit 1; }
[ -f "configs/constellation_${CFG_DS}.yml" ] || { echo "missing configs/constellation_${CFG_DS}.yml" >&2; exit 1; }
for ARM in $ARMS; do BB=shf05 arm_spec "$ARM" || { echo "unknown arm $ARM" >&2; exit 1; }; done
if [ "${SKIP_CHECK:-0}" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== preflight: tools/hybrid_check.py (CPU)"
  $PYTHON tools/hybrid_check.py || { echo "preflight failed" >&2; exit 1; }
fi

run_one() {   # bb arm seed
  local BB="$1" ARM="$2" SEED="$3"
  arm_spec "$ARM"
  local OUT="${ROOT}/${DS}" EXP="${DS}_${ARM%%_*}_${BB}_${ARM#*_}_s${SEED}"
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "SKIP (done): ${DS}/$EXP"; return 0
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY ${DS}/$EXP  model=$MODEL loss=$LOSS workers=$WORKERS/$EVAL_WORKERS ${NOPT[*]:-}"
    return 0
  fi
  rm -rf "${OUT}/${EXP}_test" "${OUT}/${EXP}_val"
  mkdir -p "$OUT"
  local RESUME=()
  [ -f "${OUT}/${EXP}/last.pth.tar" ] && RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")
  local T0; T0=$(date +%s)
  echo "== train ${DS}/$EXP  [model $MODEL${NOPT[*]:+, from scratch}]"
  $PYTHON src/drivers/vision/main_starstem.py "$DDIR" \
    --config "configs/constellation_${CFG_DS}.yml" --output "$OUT" --experiment "$EXP" \
    --model "$MODEL" --loss-name "$LOSS" --seed "$SEED" \
    --workers "$WORKERS" --val-workers "$EVAL_WORKERS" --aug-device "$AUG_DEVICE" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    --final-eval test,val --save-best-at-end \
    ${NOPT[@]+"${NOPT[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"} \
    || { echo "train failed: $EXP" >&2; return 1; }
  [ -f "${OUT}/${EXP}/model_best.pth.tar" ] || { echo "no model_best for $EXP" >&2; return 1; }
  rm -f "${OUT}/${EXP}"/checkpoint-*.pth.tar "${OUT}/${EXP}/last.pth.tar"
  echo "${DS} $(( $(date +%s) - T0 )) $EXP" >> "${ROOT}/timing.log"
}

for SEED in $SEEDS; do for BB in $BACKBONES; do for ARM in $ARMS; do
  run_one "$BB" "$ARM" "$SEED" || exit 1
done; done; done

[ "${DRY_RUN:-0}" = 1 ] && exit 0
$PYTHON tools/constellation_table.py --root "$ROOT"
