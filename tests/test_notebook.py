from pathlib import Path

from nbclient import NotebookClient
import nbformat
import pytest

from mqtt_dos.config import RAW_DATA_PATH

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="CSV bruto ausente")
@pytest.mark.parametrize("name", ["training.ipynb", "experiments.ipynb"])
def test_notebook_runs_from_top_to_bottom(name, monkeypatch):
    monkeypatch.setenv("MQTT_DOS_SMOKE", "1")
    path = NOTEBOOKS / name
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )

    client.execute()
