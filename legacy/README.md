# Legacy (v1)

First version of the project, the one behind the first submission attempt. It is kept for reference only: it does
not depend on `src/` or `edge/`, has its own environment and is not maintained.

| Path | What it is |
|---|---|
| `api_inference/` | FastAPI benchmark API that was run on the Raspberry Pi (own `requirements.txt`, Dockerfile and stress-test client) |
| `notebooks/` | `04_pipeline.ipynb` (selectors × models with Optuna) and `04_svm.ipynb`, plus `run_pipeline.py` |
| `scripts/`, `main.py`, `Makefile` | Script version of the pipeline and plotting scripts |
| `paretto/` | Pareto-frontier scripts and figures |
| `requirements.txt`, `environment.yml` | Environment of this version (different `scikit-learn` and `pandas` ranges from the root project: do not mix) |

## Running it

```bash
cd legacy
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is read through `legacy/data`, a link to the root `data/` folder, so the file goes in
the same place as for the new project (`data/raw/MQTT Under Attack Dataset/DoS.csv`).

Run `notebooks/04_pipeline.ipynb` first and then `notebooks/04_svm.ipynb`. They write the trained
models and the reports to `legacy/models/` and `legacy/reports_refactored/` (git-ignored). The
old results can be recreated by running them again.

The inference API starts with Docker (`cd api_inference && docker compose build && docker compose up -d`)
or with `uvicorn app.main:app --port 8000`. Its README describes the endpoints and the stress test.
Addresses of the device in these documents were replaced by `<PI_IP>`.
