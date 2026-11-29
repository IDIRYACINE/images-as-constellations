# StarStem

Code for the paper *Images as Constellations: Star-Graph Networks on Pretrained Stem Features for
Parameter-Efficient Medical Image Classification* (International Journal of Imaging Systems and
Technology).

StarStem keeps the stem of a pretrained lightweight CNN (cut at stride 8) and replaces its deep
stages with a small graph network over the block hierarchy of the image (the constellation).
StarStem-C runs the graph on the two coarser levels only.

## Setup

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
```

## Data

MedMNIST at 224x224: BreastMNIST, RetinaMNIST, DermaMNIST (development) and OrganSMNIST,
PneumoniaMNIST (confirmation).

```bash
./constellation_fullpaper.sh data
venv/bin/python tools/prepare_dermamnist_c.py --help
```

The first command downloads the MedMNIST files into `data/<ds>mnist_224` (through
`tools/prepare_medmnist.py`) and builds the Graham-preprocessed RetinaMNIST. The second builds the
lesion-grouped DermaMNIST-C split.

## Models

| Name | What it is |
|---|---|
| `sr_<bb>` | pretrained ShuffleNetV2 0.5 (`shf05`), SqueezeNet 1.1 (`sqz11`) or MobileNetV3-Small (`mnv3s`) |
| `star_cellgnn` | star-graph network on the constellation, from scratch |
| `hys_<bb>_cellgnn` | StarStem |
| `hys_<bb>_cellgnn_coarse` | StarStem-C |
| `hys_<bb>_mlp` | control: same stem, parameter-matched pooling + MLP head |
| `hyp_<bb>_cellgnn` | control: full CNN and graph network in parallel |

Models are registered in `src/models/` (`backbones`, `stargraph`, `hybrid`) and trained through
`src/drivers/vision/main_starstem.py`. Training needs a CUDA GPU.

## Training

Every launcher accepts `DRY_RUN=1` to print the job list without training.

```bash
./constellation_fullpaper.sh train
./hybrid.sh breast shf05 sqz11 mnv3s
./stargraph.sh breast
./constellation.sh breast shf05
./ijist_revision.sh
```

- `constellation_fullpaper.sh` runs the full grid of the paper on all five datasets.
- `hybrid.sh`, `stargraph.sh` and `constellation.sh` run one dataset at a time.
- `ijist_revision.sh` runs the revision experiments: the MLP control, the missing parallel
  hybrid seeds and DermaMNIST-C.

Protocol (all arms): `configs/constellation_<ds>.yml`, AdamW 1e-3, cosine schedule, 60 epochs,
batch 32, seeds 42 123 456 789 1337, checkpoint chosen by validation AUC.

## Tables and statistics

```bash
./constellation_fullpaper.sh build
venv/bin/python tools/constellation_stats.py --help
venv/bin/python tools/constellation_lesion_table.py --help
venv/bin/python tools/constellation_latency.py --help
```

- `build` aggregates the runs in `output/train/constellation` into LaTeX tables and figures in
  `paper/` (set `PAPER=` to change it).
- `constellation_stats.py`: Holm-corrected paired tests and test-set intervals.
- `constellation_lesion_table.py`: the DermaMNIST-C table.
- `constellation_latency.py`: CPU latency and peak activation memory.

## Checks (CPU, no data needed)

```bash
venv/bin/python tools/hybrid_check.py
venv/bin/python tools/stargraph_check.py
venv/bin/python tools/constellation_check.py
```
