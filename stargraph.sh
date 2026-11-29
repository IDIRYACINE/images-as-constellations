#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Star-graph networks: graph neural networks on the image's constellation (models/stargraph/net.py),
# trained from scratch beside the CNN arms of constellation.sh. One dataset per call; you name the
# models (default: all three).
#
#   ./stargraph.sh breast                    # gnn cellgnn hgnn, seeds 42 123 456
#   ./stargraph.sh retina hgnn               # one model
#   DRY_RUN=1 ./stargraph.sh retina          # print the job list and stop
#
# Models (the graph is built inside the model from the plain image):
#   gnn      gated GNN (GatedGCN) on stars (8, 16, 32 px blocks) + links (h / v neighbours, up to
#            the parent star); stars and links both carry learned features
#   cellgnn  + 2-cells: every square of 4 neighbouring stars is a face that talks to its 4 links
#   hgnn     hyperbolic: star embeddings on the Poincare ball (HGCN-style), the gate also sees
#            the hyperbolic distance between the two stars
#   gnn_noedge  ablation of gnn: no link features (gates from the two stars only, edges not updated)
#   gnn_flat    ablation of gnn: no parent / child edges, so the three levels never exchange messages
#
# No pretrained weights exist for these, so the fair comparison is constellation.sh's _scratch
# arms (none_scratch, hconst_scratch): same protocol, nothing pretrained.
#
# Knobs (environment): SEEDS="42 123 456"  AUG_DEVICE=gpu|cpu (default gpu)
#   EXTRA="..." extra trainer flags   WORKERS / EVAL_WORKERS
#   PYTHON (default venv/bin/python, venv/Scripts/python.exe on Windows, else python)
#   SKIP_CHECK=1 skip the CPU preflight (tools/stargraph_check.py)
#
# Protocol: configs/constellation_<dataset>.yml (AdamW 1e-3 cosine, 60 epochs, batch 32, the
# geometric augmentation of constellation.sh) with --no-pretrained, model_best by val AUC, then test and val of it.
# Runs:  output/train/constellation/<dataset>/<dataset>_star_<model>_s<seed>{,_test,_val}
# Table: output/train/constellation/summary.txt, section "star graph nets vs CNNs from scratch".
# Finished runs are skipped; an interrupted one resumes from last.pth.tar.
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

usage() { echo "usage: stargraph.sh breast|retina|retina_graham|derma|organs|pneumonia [gnn|cellgnn|hgnn|gnn_noedge|gnn_flat]..." >&2; exit 1; }
[ "$#" -ge 1 ] || usage
DS="$1"; shift
MODELS="${*:-gnn cellgnn hgnn}"

if [ -z "${PYTHON:-}" ]; then   # repo venv (macOS/Linux, then Windows), else the active python
  for P in venv/bin/python venv/Scripts/python.exe; do [ -x "$P" ] && { PYTHON="$P"; break; }; done
  PYTHON="${PYTHON:-python}"
fi
# One OpenBLAS thread per process: on Windows every spawned loader worker imports numpy, and
# OpenBLAS commits buffers per core at import -- with the persistent train workers alive, the
# final-eval workers on organs ran out of commit memory ("OpenBLAS error: Memory allocation").
# Torch does the training maths, so nothing measured changes.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
SEEDS="${SEEDS:-42 123 456}"
DATA_ROOT="${DATA_ROOT:-./data}"
AUG_DEVICE="${AUG_DEVICE:-gpu}"
WORKERS="${WORKERS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-2}"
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
# retina_graham: the ordinal protocol -- Graham-preprocessed fundus (data/retinamnist_224_graham,
# built by tools/graham_preprocess.py if missing) and the linear-grade loss ce_lin
[ "$DS" = retina_graham ] && LOSS="${LOSS:-ce_lin}" || LOSS="${LOSS:-ce}"
if [ ! -d "$DDIR" ] && [ "$DS" = retina_graham ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== building $DDIR (tools/graham_preprocess.py)"
  $PYTHON tools/graham_preprocess.py "${DDIR%_graham}" "$DDIR" || { echo "graham build failed" >&2; exit 1; }
fi
for M in $MODELS; do case "$M" in gnn|cellgnn|hgnn|gnn_noedge|gnn_flat) ;; *) echo "unknown model $M" >&2; usage ;; esac; done

# ---- preflight
[ -d "$DDIR" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing dataset dir $DDIR" >&2; exit 1; }
[ -f "configs/constellation_${CFG_DS}.yml" ] || { echo "missing configs/constellation_${CFG_DS}.yml" >&2; exit 1; }
if [ "${SKIP_CHECK:-0}" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== preflight: tools/stargraph_check.py (CPU)"
  $PYTHON tools/stargraph_check.py || { echo "preflight failed" >&2; exit 1; }
fi

run_one() {   # model seed
  local M="$1" SEED="$2"
  local OUT="${ROOT}/${DS}" EXP="${DS}_star_${M}_s${SEED}"
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "SKIP (done): ${DS}/$EXP"; return 0
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY ${DS}/$EXP  model=star_${M} --no-pretrained loss=$LOSS"
    return 0
  fi
  rm -rf "${OUT}/${EXP}_test" "${OUT}/${EXP}_val"
  mkdir -p "$OUT"
  local RESUME=()
  [ -f "${OUT}/${EXP}/last.pth.tar" ] && RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")
  local T0; T0=$(date +%s)
  echo "== train ${DS}/$EXP  [model star_${M}, from scratch]"
  $PYTHON src/drivers/vision/main_starstem.py "$DDIR" \
    --config "configs/constellation_${CFG_DS}.yml" --output "$OUT" --experiment "$EXP" \
    --model "star_${M}" --no-pretrained --loss-name "$LOSS" --seed "$SEED" \
    --workers "$WORKERS" --val-workers "$EVAL_WORKERS" --aug-device "$AUG_DEVICE" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    --final-eval test,val --save-best-at-end \
    ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"} \
    || { echo "train failed: $EXP" >&2; return 1; }
  [ -f "${OUT}/${EXP}/model_best.pth.tar" ] || { echo "no model_best for $EXP" >&2; return 1; }
  rm -f "${OUT}/${EXP}"/checkpoint-*.pth.tar "${OUT}/${EXP}/last.pth.tar"
  echo "${DS} $(( $(date +%s) - T0 )) $EXP" >> "${ROOT}/timing.log"
}

for SEED in $SEEDS; do for M in $MODELS; do
  run_one "$M" "$SEED" || exit 1
done; done

[ "${DRY_RUN:-0}" = 1 ] && exit 0
$PYTHON tools/constellation_table.py --root "$ROOT"
