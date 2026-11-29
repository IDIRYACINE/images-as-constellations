#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Full-paper launcher for the constellation paper
# (StarStem / Images as Constellations).
#
#   ./constellation_fullpaper.sh                 # data, train, build -- the paper end to end
#   ./constellation_fullpaper.sh train           # only the grid
#   ./constellation_fullpaper.sh build           # only tables, figures and the PDF from the runs
#   DRY_RUN=1 ./constellation_fullpaper.sh train # the job list, nothing trained
#
#   CONFIRM_DATASETS="" ...       the development tasks only (the paper as it was)
#   DATASETS="" ...               the confirmation tasks only
#
# Stages, always in this order:
#   data    build data/<ds>mnist_224 from the MedMNIST npz if missing (tools/prepare_medmnist.py's
#           download + extract) and data/retinamnist_224_graham from it (tools/graham_preprocess.py);
#           check every split has exactly the config's number of class folders (a duplicated
#           folder once crashed the loss with an out-of-range label)
#
# Development datasets (DATASETS, the full grid below): breast, derma (cross-entropy) and retina_graham -- the ordinal task as the diabetic-
# retinopathy challenge treats it: Graham-preprocessed fundus images (data/retinamnist_224_graham)
# and the linear-grade loss ce_lin (CE + 0.2 * 0.5 (E[grade] - grade)^2); its tables add the
# quadratic weighted kappa. The plain retina runs (retina) stay where they are, unused here.
#
# Confirmation datasets (CONFIRM_DATASETS): organs (OrganSMNIST, 11 classes, gray, no hflip --
# left/right label pairs) and pneumonia (PneumoniaMNIST, binary, gray, no hflip -- fixed chest
# handedness); see configs/constellation_{organs,pneumonia}.yml. Held-out tasks, never used to
# choose anything. They now train the full grid; the CONFIRM_* blocks below only choose the rows
# of tables/confirm.tex (the arms each claim of the abstract rests on) --
#   pretrained  none hconst_pt                     hybrid vs pretrained image; hconst on a pretrained stem
#   scratch     none_scratch stars_scratch hconst_scratch hconst4_scratch
#               hconst from scratch, 4 scales, and links-not-stars (stars vs hconst)
#   graph       cellgnn                            the graph net alone
#   hybrid      hys_cellgnn hys_cellgnn_scratch    the hybrid and its pretrained-stem tie
#   = 6 CNN arms x 3 backbones + 1 graph net + 2 hybrids x 3 backbones = 25 runs per seed,
#     125 per dataset with 5 seeds.
# They appear in tables/datasets.tex, the dataset figures and tables/confirm.tex (the confirmation
# arms on all five datasets); the full-grid tables stay on the development datasets.
#   train   SEED-MAJOR: for each seed, every development dataset, then
#             constellation.sh <ds> $BACKBONES   ARMS = PRETRAINED_ARMS + SCRATCH_ARMS
#             stargraph.sh     <ds> $GRAPH
#             hybrid.sh        <ds> $BACKBONES   ARMS = HYBRID
#           then every confirmation dataset with the same blocks,
#           so after each seed pass the table is complete with one more seed. Finished runs are
#           skipped, an interrupted one resumes.
#   build   tools/constellation_table.py (text summary) and tools/constellation_paper.py (LaTeX
#           tables + figures into the paper folder), into $PAPER (default ./paper).
#
# The grid (DATASETS x arms x BACKBONES x SEEDS):
#   pretrained  none haar logpolar stars const hconst const_pt hconst_pt
#               the encodings on ImageNet-pretrained backbones; _pt keep the pretrained first conv
#   scratch     none haar logpolar stars const uconst hstars pconst hconst hconst2 hconst4, all _scratch
#               the ablation: star type {box, Poisson} x links {none, hvd, hv+up} is a full 2 x 3
#               factorial (stars const uconst / hstars pconst hconst), scales 2 / 3 / 4 for hconst,
#               and the Haar and log-polar encodings as the other re-encodings
#   graph       gnn cellgnn hgnn gnn_noedge gnn_flat (star-graph nets, from scratch, no backbone)
#   hybrid      hys_cellgnn hys_cellgnn_scratch hyp_cellgnn (hybrid.sh): pretrained CNN + star graph,
#               serial (pretrained stem to stride 8 -> star features -> cellgnn; _scratch = random stem)
#               and parallel (full pretrained CNN + cellgnn, logits summed, graph head zero at init);
#               the lighter serial hybrids: hys_cellgnn_coarse (graph on the two
#               coarse levels only) and its cost control hys_cellgnn48 (the full graph at width 48)
#   = 19 CNN arms x 3 backbones + 5 graph nets + 5 hybrids x 3 backbones, per dataset and seed.
#
# Knobs (environment):
#   DATASETS="breast retina_graham derma"   CONFIRM_DATASETS="organs pneumonia"   ("" = none)
#   BACKBONES="shf05 sqz11 mnv3s"   SEEDS="42 123 456 789 1337"
#   PRETRAINED_ARMS / SCRATCH_ARMS / GRAPH / HYBRID   override a block ("" switches it off)
#   CONFIRM_PRETRAINED_ARMS / CONFIRM_SCRATCH_ARMS / CONFIRM_GRAPH / CONFIRM_HYBRID   the rows of
#   tables/confirm.tex (build only; training uses the blocks above on every dataset)
#   ROOT (default ./output/train/constellation: the run folders, read by build too)
#   AUG_DEVICE=gpu|cpu   EXTRA="..."   WORKERS   EVAL_WORKERS   DRY_RUN=1
#   PYTHON (default venv/bin/python, venv/Scripts/python.exe on Windows, else python)
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

STAGES="${*:-data train build}"
for S in $STAGES; do case "$S" in data|train|build) ;; *) echo "usage: constellation_fullpaper.sh [data] [train] [build]" >&2; exit 1 ;; esac; done
want() { case " $STAGES " in *" $1 "*) return 0 ;; esac; return 1; }

if [ -z "${PYTHON:-}" ]; then   # repo venv (macOS/Linux, then Windows), else the active python
  for P in venv/bin/python venv/Scripts/python.exe; do [ -x "$P" ] && { PYTHON="$P"; break; }; done
  PYTHON="${PYTHON:-python}"
fi
export PYTHON
export AUG_DEVICE="${AUG_DEVICE:-gpu}"
DATASETS="${DATASETS-breast retina_graham derma}"
CONFIRM_DATASETS="${CONFIRM_DATASETS-organs pneumonia}"
BACKBONES="${BACKBONES:-shf05 sqz11 mnv3s}"
SEEDS="${SEEDS:-42 123 456 789 1337}"
PRETRAINED_ARMS="${PRETRAINED_ARMS-none haar logpolar stars const hconst const_pt hconst_pt}"
SCRATCH_ARMS="${SCRATCH_ARMS-none_scratch haar_scratch logpolar_scratch stars_scratch const_scratch uconst_scratch hstars_scratch pconst_scratch hconst_scratch hconst2_scratch hconst4_scratch}"
GRAPH="${GRAPH-gnn cellgnn hgnn gnn_noedge gnn_flat}"
HYBRID="${HYBRID-hys_cellgnn hys_cellgnn_scratch hyp_cellgnn hys_cellgnn_coarse hys_cellgnn48 hys_mlp}"
CONFIRM_PRETRAINED_ARMS="${CONFIRM_PRETRAINED_ARMS-none hconst_pt}"
CONFIRM_SCRATCH_ARMS="${CONFIRM_SCRATCH_ARMS-none_scratch stars_scratch hconst_scratch hconst4_scratch}"
CONFIRM_GRAPH="${CONFIRM_GRAPH-cellgnn}"
CONFIRM_HYBRID="${CONFIRM_HYBRID-hys_cellgnn hys_cellgnn_scratch hys_cellgnn_coarse hys_cellgnn48 hys_mlp}"
DATA_ROOT="${DATA_ROOT:-./data}"
ROOT="${ROOT:-./output/train/constellation}"
export ROOT
PAPER="${PAPER:-paper}"
PAPER_DATASETS="${PAPER_DATASETS:-$DATASETS $CONFIRM_DATASETS}"
PAPER_CONFIRM_DATASETS="${PAPER_CONFIRM_DATASETS:-}"

dataset_dir() {
  case "$1" in
    breast) echo "${DATA_ROOT}/${BREAST_DIR:-breastmnist_224}" ;;
    retina) echo "${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}" ;;
    derma)  echo "${DATA_ROOT}/${DERMA_DIR:-dermamnist_224}" ;;
    retina_graham) echo "${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}_graham" ;;
    organs) echo "${DATA_ROOT}/${ORGANS_DIR:-organsmnist_224}" ;;
    pneumonia) echo "${DATA_ROOT}/${PNEUMONIA_DIR:-pneumoniamnist_224}" ;;
    *) return 1 ;;
  esac
}

# ---- data
if want data; then
  for DS in $DATASETS $CONFIRM_DATASETS; do
    D="$(dataset_dir "$DS")" || { echo "unknown dataset $DS (breast|retina|retina_graham|derma|organs|pneumonia)" >&2; exit 1; }
    if [ "$DS" = retina_graham ] && [ ! -d "$D/train" ]; then
      SRC="$(dataset_dir retina)"
      [ -d "$SRC/train" ] || { echo "missing $SRC, needed to build $D" >&2; exit 1; }
      echo "== data: building $D (tools/graham_preprocess.py)"
      $PYTHON tools/graham_preprocess.py "$SRC" "$D" || { echo "graham build failed" >&2; exit 1; }
    fi
    if [ ! -d "$D/train" ]; then
      [ "$DATA_ROOT" = ./data ] || { echo "missing $D (prepare_medmnist builds under ./data only)" >&2; exit 1; }
      echo "== data: building $D"
      $PYTHON - "${DS%_graham}mnist" <<'PY' || { echo "data build failed for $DS" >&2; exit 1; }
import sys
sys.path.insert(0, "tools")
import prepare_medmnist as p
mm = p.medmnist_module()
p.extract(mm, sys.argv[1], p.download(mm, sys.argv[1]))
PY
    fi
    CFG="configs/constellation_${DS%_graham}.yml"
    [ -f "$CFG" ] || { echo "missing $CFG" >&2; exit 1; }
    NC="$(awk '/^num_classes:/{print $2}' "$CFG")"
    for SP in train val test; do
      N="$(find "$D/$SP" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"
      [ "$N" = "$NC" ] || { echo "$D/$SP has $N class folders, $CFG says $NC -- duplicated or missing folders?" >&2; exit 1; }
    done
    echo "== data: $D ok ($NC classes, $(find "$D/train" -type f | wc -l | tr -d ' ') train images)"
  done
fi

# ---- train
# Each block is retried up to RETRIES
# times (default 3, 60 s apart): finished runs are skipped, so a retry only redoes the run that
# crashed. A failure that repeats every time (a real bug, a full disk) still stops after RETRIES.
RETRIES="${RETRIES:-3}"
retry() {   # label cmd...
  local LABEL="$1" i; shift
  for (( i = 1; i <= RETRIES; i++ )); do
    "$@" && return 0
    [ "${DRY_RUN:-0}" = 1 ] && break
    echo "== $LABEL failed (attempt $i/$RETRIES)$( [ "$i" -lt "$RETRIES" ] && echo ', retrying in 60 s')" >&2
    [ "$i" -lt "$RETRIES" ] && sleep 60
  done
  echo "$LABEL failed" >&2; exit 1
}
train_ds() {   # ds pretrained-arms scratch-arms graph hybrid  (SEED, BACKBONES, CHECKED from the caller)
  local DS="$1" ARMS_ALL GR="$4" HY="$5"
  ARMS_ALL="$(echo $2 $3)"
  if [ -n "$ARMS_ALL" ]; then
    echo "== train seed $SEED, $DS: CNN arms on $BACKBONES"
    retry "constellation.sh ($DS, seed $SEED)" \
      env SEEDS="$SEED" ARMS="$ARMS_ALL" SKIP_CHECK="$CHECKED" bash ./constellation.sh "$DS" $BACKBONES
  fi
  if [ -n "$GR" ]; then
    echo "== train seed $SEED, $DS: star-graph nets"
    retry "stargraph.sh ($DS, seed $SEED)" \
      env SEEDS="$SEED" SKIP_CHECK="$CHECKED" bash ./stargraph.sh "$DS" $GR
  fi
  if [ -n "$HY" ]; then
    echo "== train seed $SEED, $DS: CNN + star-graph hybrids on $BACKBONES"
    retry "hybrid.sh ($DS, seed $SEED)" \
      env SEEDS="$SEED" ARMS="$HY" SKIP_CHECK="$CHECKED" bash ./hybrid.sh "$DS" $BACKBONES
  fi
  CHECKED=1      # the CPU preflights once per invocation are enough
}
if want train; then
  CHECKED="${SKIP_CHECK:-0}"
  for SEED in $SEEDS; do
    for DS in $DATASETS; do
      train_ds "$DS" "$PRETRAINED_ARMS" "$SCRATCH_ARMS" "$GRAPH" "$HYBRID"
    done
    for DS in $CONFIRM_DATASETS; do   # the full grid too; CONFIRM_* only pick the confirm.tex rows
      train_ds "$DS" "$PRETRAINED_ARMS" "$SCRATCH_ARMS" "$GRAPH" "$HYBRID"
    done
  done
fi

# ---- build
if want build && [ "${DRY_RUN:-0}" != 1 ]; then
  $PYTHON tools/constellation_table.py --root "$ROOT" > /dev/null || { echo "summary failed" >&2; exit 1; }
  echo "== build: summary in $ROOT/summary.txt"
  DATA_DIRS=(); for DS in $PAPER_DATASETS; do DATA_DIRS+=("$DS=$(dataset_dir "$DS")"); done
  $PYTHON tools/constellation_paper.py --out "$PAPER" --root "$ROOT" --datasets "$PAPER_DATASETS" \
    --data "${DATA_DIRS[@]}" --backbones "$BACKBONES" --seeds "$SEEDS" \
    --pretrained-arms "$PRETRAINED_ARMS" --scratch-arms "$SCRATCH_ARMS" --graph "$GRAPH" --hybrid "$HYBRID" \
    --confirm-datasets "$PAPER_CONFIRM_DATASETS" --confirm-pretrained-arms "$CONFIRM_PRETRAINED_ARMS" \
    --confirm-scratch-arms "$CONFIRM_SCRATCH_ARMS" --confirm-graph "$CONFIRM_GRAPH" --confirm-hybrid "$CONFIRM_HYBRID" \
    || { echo "tables failed" >&2; exit 1; }
  echo "== build: LaTeX tables in $PAPER/tables, figures in $PAPER/assets"
fi
