#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# Constellation input experiment (+ hyperbolic and log-polar arms): re-encode each channel as stars (block means at scales 1, 2, 4
# px) linked to their neighbouring stars (h, v, d differences), and compare with the plain image
# and the Haar wavelet bands. One dataset per call; you name the backbones.
#
#   ./constellation.sh breast sqz11              # one backbone
#   ./constellation.sh retina shf05 sqz11        # several, run in the order given
#   ARMS="const stars" ./constellation.sh breast mnv3s
#   DRY_RUN=1 ./constellation.sh retina shf05    # print the job list and stop
#
# Datasets: breast, organs, pneumonia (gray, transform on one channel) | retina, retina_graham, derma
# (RGB, transform on each channel).
# Backbones: shf05 (ShuffleNetV2 x0.5) | sqz11 (SqueezeNet 1.1) | mnv3s (MobileNetV3-small).
#
# The transform is data_aug/constellation.py, applied by the trainer (--wavelet const|stars)
# after the augmentation, identically on train, val and test. Model sr_<bb>_in<C>: the pretrained
# backbone with a fresh first conv over C channels after an input BatchNorm.
#
# Arms (default ARMS="none haar stars const hconst logpolar const_pt hconst_pt"):
#   none     the plain image, model sr_<bb>
#   haar     one Haar level: 4 bands per channel at half resolution
#   const    the constellation: 4 bands (star, h, v, d) x 3 scales per channel, full resolution
#            breast 12 channels, retina 36
#   stars    control: the 3 star bands alone (breast 3, retina 9) -- const vs stars is what the
#            links add, const vs haar is linking neighbours instead of the Haar tree
#   hconst   the hyperbolic constellation: stars = the image's hyperbolic Poisson extension into
#            H^3 at heights 1, 2 (scale 1 = the image), links h, v + `up` to the parent star
#            along the vertical geodesic; breast 12, retina 36 -- hconst vs const is the geometry
#   logpolar the image resampled to (log r, angle) about its centre: zoom and rotation become
#            shifts; same channels, the plain pretrained model sr_<bb> (not lossless: foveated)
#   const_pt / hconst_pt   const / hconst with the PRETRAINED first conv kept (model
#            sr_<bb>_inpt<n>x12): the image bands meet the pretrained filters, every other band
#            meets filters that start at zero, so at step 0 the model IS the plain pretrained
#            model -- vs none, this is "image + constellation" with no pretraining handicap
#   hstars / pconst   ablations of hconst: Poisson stars alone (vs stars: the star type) and
#            Poisson stars + const's h, v, d links (vs const: star type; vs hconst: up vs d link)
#   uconst   box stars + hconst's h, v, up links: with the above, star type {box, Poisson} x
#            links {none, h v d, h v up} is a full 2 x 3 factorial
#   none_scratch / hconst_scratch   none / hconst with NO pretraining anywhere: the whole
#            network starts from random weights (--no-pretrained) -- the encoding vs the image
#            when neither has ImageNet behind it. Any non-_pt arm takes the _scratch suffix.
#   const<J> / stars<J> / hconst<J>   another number of scales, J = 2..4 (const4: 1, 2, 4, 8);
#            also const_pt<J> / hconst_pt<J>
#
# Knobs (environment): ARMS  SEEDS="42 123 456"  AUG_DEVICE=gpu|cpu (default gpu)
#   EXTRA="..." extra trainer flags   WORKERS / EVAL_WORKERS   PYTHON (default venv/bin/python, venv/Scripts/python.exe on Windows, else python)
#   SKIP_CHECK=1 skip the CPU preflight (tools/constellation_check.py)
#
# Protocol: configs/constellation_<dataset>.yml (pretrained, AdamW 1e-3
# cosine, 60 epochs, batch 32, plus a geometric augmentation -- random resized crop + hflip, per
# modality, no photometric jitter, see the config headers -- identical for every arm and run on
# the GPU so the crop of a (seed, batch) is the same across arms), model_best by val AUC, then
# test and val of that checkpoint.
# Runs:  output/train/constellation/<dataset>/<dataset>_sr_<bb>_<arm>_s<seed>{,_test,_val}
# Table: output/train/constellation/summary.txt (rebuilt after every call from all finished runs).
# Finished runs are skipped; an interrupted one resumes from last.pth.tar.
# -----------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1

usage() { echo "usage: constellation.sh breast|retina|retina_graham|derma|organs|pneumonia <shf05|sqz11|mnv3s>..." >&2; exit 1; }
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
ARMS="${ARMS:-none haar stars const hconst logpolar const_pt hconst_pt none_scratch hconst_scratch}"
SEEDS="${SEEDS:-42 123 456}"
DATA_ROOT="${DATA_ROOT:-./data}"
AUG_DEVICE="${AUG_DEVICE:-gpu}"
WORKERS="${WORKERS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-2}"
ROOT="${ROOT:-./output/train/constellation}"
read -ra EXTRA <<< "${EXTRA:-}"

case "$DS" in
  breast) DDIR="${DATA_ROOT}/${BREAST_DIR:-breastmnist_224}"; CH=1; RGB=() ;;
  retina) DDIR="${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}"; CH=3; RGB=(--wavelet-rgb) ;;
  derma)  DDIR="${DATA_ROOT}/${DERMA_DIR:-dermamnist_224}"; CH=3; RGB=(--wavelet-rgb) ;;
  organs) DDIR="${DATA_ROOT}/${ORGANS_DIR:-organsmnist_224}"; CH=1; RGB=() ;;
  pneumonia) DDIR="${DATA_ROOT}/${PNEUMONIA_DIR:-pneumoniamnist_224}"; CH=1; RGB=() ;;
  retina_graham) DDIR="${DATA_ROOT}/${RETINA_DIR:-retinamnist_224}_graham"; CH=3; RGB=(--wavelet-rgb) ;;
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
for BB in $BACKBONES; do case "$BB" in shf05|sqz11|mnv3s) ;; *) echo "unknown backbone $BB" >&2; usage ;; esac; done

# arm -> MODEL_SUFFIX, WFLAGS
arm_spec() {
  local A="$1" J=3 KIND PER PT=0 NOPT=()
  MODEL_SUFFIX=""; WFLAGS=()
  case "$A" in *_scratch) NOPT=(--no-pretrained); A="${A%_scratch}" ;; esac
  case "$A" in const_pt*|hconst_pt*) [ ${#NOPT[@]} = 0 ] || return 1; PT=1; A="${A/_pt/}" ;; esac
  case "$A" in
    none) WFLAGS=(${NOPT[@]+"${NOPT[@]}"}); return 0 ;;
    haar) MODEL_SUFFIX="_in$(( CH * 4 ))"; WFLAGS=(--wavelet haar --wavelet-levels 1 ${RGB[@]+"${RGB[@]}"} ${NOPT[@]+"${NOPT[@]}"}); return 0 ;;
    logpolar) WFLAGS=(--wavelet logpolar ${NOPT[@]+"${NOPT[@]}"}); return 0 ;;
    const|stars|hconst|hstars|pconst|uconst) KIND="$A" ;;
    const[2-4]|stars[2-4]|hconst[2-4]|hstars[2-4]|pconst[2-4]|uconst[2-4]) KIND="${A%?}"; J="${A: -1}" ;;
    *) return 1 ;;
  esac
  case "$KIND" in stars|hstars) PER=$J ;; *) PER=$(( 4 * J )) ;; esac
  MODEL_SUFFIX="_in$(( CH * PER ))"
  [ "$PT" = 1 ] && MODEL_SUFFIX="_inpt${CH}x${PER}"
  WFLAGS=(--wavelet "$KIND" --wavelet-levels "$J" ${RGB[@]+"${RGB[@]}"} ${NOPT[@]+"${NOPT[@]}"})
}

# ---- preflight
[ -d "$DDIR" ] || [ "${DRY_RUN:-0}" = 1 ] || { echo "missing dataset dir $DDIR" >&2; exit 1; }
[ -f "configs/constellation_${CFG_DS}.yml" ] || { echo "missing configs/constellation_${CFG_DS}.yml" >&2; exit 1; }
for ARM in $ARMS; do arm_spec "$ARM" || { echo "unknown arm $ARM" >&2; exit 1; }; done
if [ "${SKIP_CHECK:-0}" != 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
  echo "== preflight: tools/constellation_check.py (CPU)"
  $PYTHON tools/constellation_check.py || { echo "preflight failed" >&2; exit 1; }
fi

run_one() {   # bb arm seed
  local BB="$1" ARM="$2" SEED="$3"
  arm_spec "$ARM"
  local OUT="${ROOT}/${DS}" EXP="${DS}_sr_${BB}_${ARM}_s${SEED}"
  if [ -f "${OUT}/${EXP}_test/summary.csv" ] && [ -f "${OUT}/${EXP}_val/summary.csv" ]; then
    echo "SKIP (done): ${DS}/$EXP"; return 0
  fi
  if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "DRY ${DS}/$EXP  model=sr_${BB}${MODEL_SUFFIX} loss=$LOSS ${WFLAGS[*]:-}"
    return 0
  fi
  rm -rf "${OUT}/${EXP}_test" "${OUT}/${EXP}_val"
  mkdir -p "$OUT"
  local RESUME=()
  [ -f "${OUT}/${EXP}/last.pth.tar" ] && RESUME=(--resume "${OUT}/${EXP}/last.pth.tar")
  local T0; T0=$(date +%s)
  echo "== train ${DS}/$EXP  [model sr_${BB}${MODEL_SUFFIX}, ${WFLAGS[*]:-plain image}]"
  $PYTHON src/drivers/vision/main_starstem.py "$DDIR" \
    --config "configs/constellation_${CFG_DS}.yml" --output "$OUT" --experiment "$EXP" \
    --model "sr_${BB}${MODEL_SUFFIX}" --loss-name "$LOSS" --seed "$SEED" \
    --workers "$WORKERS" --val-workers "$EVAL_WORKERS" --aug-device "$AUG_DEVICE" \
    --cache-dataset --cache-tensors --use-multi-epochs-loader \
    --final-eval test,val --save-best-at-end \
    ${WFLAGS[@]+"${WFLAGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} ${RESUME[@]+"${RESUME[@]}"} \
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
