# mqtt-edge-dos-detection

DoS detection for MQTT on resource-constrained edge devices (Raspberry Pi): a leakage-aware
training protocol, a minimal device-side inference service, and the tooling to measure what
each model costs in latency and memory.

Built on the *MQTT Under Attack Dataset* (see [Dataset and citation](#dataset-and-citation)).

## Why this repository

Most MQTT intrusion-detection results are reported on random per-packet splits, where packets
of the same network flow end up in both training and test. Here the evaluation is designed to
avoid that, and the deployment side is measured instead of assumed:

- **Flow-level splits.** Fit / validation / test (60/20/20) are drawn by network flow, so no flow
  appears in two parts. Confidence intervals resample whole flows.
- **Temporal features per flow.** Inter-packet times are computed inside each flow and never
  use the label, instead of over the whole capture.
- **Selection on validation, test read once.** The selector and model are chosen on the
  validation split with a rule fixed beforehand; the test split only confirms.
- **One inference object per model.** Every saved model is a scikit-learn `Pipeline` that takes
  raw features (imputation with a missing-value indicator, scaling and calibration inside).
- **Verifiable deployment.** The device service refuses to start unless the bundle hashes, the
  library versions and the predictions all match training.

## Status

Training, model choice and the device tooling are implemented and tested. Measurements on the
Raspberry Pi are still pending, so no latency or memory figure in this repository applies to
the device yet.

## What is in the repository

```
├── src/mqtt_dos/      training package: split, features, selectors, models, tuning, model choice
├── edge/              device package `edge_bench` (uv workspace member): profiler, bundle, API
├── notebooks/         training.ipynb and experiments.ipynb
├── tests/             tests for src/ (edge/ has its own)
├── legacy/            first version of the project (see Legacy below)
├── data/raw/          dataset goes here (not versioned)
└── outputs/           one folder per run (git-ignored)
```

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                      # create .venv with the project and the edge package
uv run pytest                # full suite (about 6 minutes: it runs both notebooks)
uv run pytest edge           # device package only
uv run ruff check && uv run ruff format --check
```

The dataset is not versioned. Download it from the article cited in
[Dataset and citation](#dataset-and-citation) and place it at:

```
data/raw/MQTT Under Attack Dataset/DoS.csv
```

Tests and notebooks that need it are skipped when the file is absent.

## Training and analysis

Everything runs from two notebooks, using the project's `.venv` as kernel:

- `notebooks/training.ipynb`: the unified grid (7 models × 6 feature selectors, Optuna) and its
  artifacts in `outputs/<run_name>/`.
- `notebooks/experiments.ipynb`: split ablations, model and selector choice, reduced feature
  budgets, external validation, and the list of configurations that go to the device.

`MQTT_DOS_SMOKE=1` runs a reduced version of `experiments.ipynb` in minutes; the full run takes
about 8 minutes.

Models: LDA, QDA, GaussianNB, DecisionTree, RandomForest, GradientBoosting, SVM.
Selectors: LowVariance, ANOVA, MutualInformation, Lasso, LinearSVC, ExtraTrees.

## On the device

`edge/` is a separate package with only what the Raspberry Pi needs (no pandas, no Optuna):

```bash
uv sync --package edge-bench --no-dev        # install only the device package
```

Profile a configuration in a fresh process (memory as PSS delta against a null model, latency
per call):

```bash
uv run python -m edge_bench.profile outputs/<run>/pi/configs/<config> --n-calls 2000
```

Serve a verified bundle:

```bash
EDGE_BUNDLE=outputs/<run>/pi/bundle EDGE_MODEL=LowVariance__DecisionTree \
  uv run uvicorn --factory edge_bench.api:app_from_env --workers 1
```

Endpoints: `GET /health`, `GET /meta`, `POST /predict` (binary float64 body with `X-Rows` and
`X-Cols` headers), `POST /predict-json`, `POST /ping` and `GET /canary/{cpu,mem}`. Use the
bundle, not the files in `configs/`: it contains portable copies that load without the
training package.

## Legacy

`legacy/` holds the first version of the project (the one behind the first submission attempt): the old
inference benchmark API, the scripts, the Pareto plots and two notebooks. It is kept for
reference, does not depend on the code above and is not maintained. See
[legacy/README.md](legacy/README.md).

## Reproducibility

- Each run writes a manifest with the configuration, commit, dataset hash and library versions.
- The device bundle carries a sha256 per file; the service recomputes predictions on stored
  test rows at startup and compares them with the ones recorded at training.
- The device needs the same scikit-learn and numpy versions as training (`uv.lock`).

## Development

- Line length 99; imports sorted by ruff.
- Python code has no docstrings: a one-line `## comment` goes at the end of the `def` / `class`
  line (after the `(` when the signature spans several lines).
- `src/`, `tests/`, `edge/` and notebooks are meant to be self-explanatory.

## Dataset and citation

This work uses the MQTT Under Attack Dataset (MQTT_UAD):

> Aveleira-Mata, J., Alaiz-Moretón, H., Bayón-Gutiérrez, M., García-Ordás, M. T.,
> Prieto-Fernandez, N., García-Rodríguez, I. (2025). *MQTT_UAD: MQTT Under Attack Dataset. A
> public dataset for the detection of attacks in IoT networks using MQTT protocol.*
> Data in Brief, 63, 112167. https://doi.org/10.1016/j.dib.2025.112167
> ([ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352340925008881))

```bibtex
@article{aveleira2025mqttuad,
  author  = {Aveleira-Mata, Jose and Alaiz-Moret{\'o}n, H{\'e}ctor and Bay{\'o}n-Guti{\'e}rrez, Mart{\'i}n and Garc{\'i}a-Ord{\'a}s, Mar{\'i}a Teresa and Prieto-Fernandez, Natalia and Garc{\'i}a-Rodr{\'i}guez, Isa{\'i}as},
  title   = {{MQTT\_UAD}: {MQTT} Under Attack Dataset. A public dataset for the detection of attacks in {IoT} networks using {MQTT} protocol},
  journal = {Data in Brief},
  volume  = {63},
  pages   = {112167},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.112167}
}
```
