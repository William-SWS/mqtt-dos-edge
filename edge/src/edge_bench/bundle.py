## O bundle que vai ao Pi: os arquivos de cada configuração e o manifesto que prova que são os do treino.

import hashlib
import json
from pathlib import Path
import shutil

MANIFEST = "bundle_manifest.json"
DATA_FILES = ("pipeline.joblib", "X_test.npy", "y_test.npy", "y_pred_expected.npy")
CONFIG_FILES = (*DATA_FILES, "config_manifest.json")


class BundleError(RuntimeError):  ## A origem do bundle já não confere com o manifesto.
    pass


def sha256_of(  ## O sha256 do conteúdo de um arquivo, em hexadecimal.
    path: Path,
) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def mismatch(  ## O que há de errado com um arquivo diante do hash esperado, ou `None` se confere.
    root: Path, path: Path, expected: str
) -> str | None:
    name = path.relative_to(root).as_posix()
    if not path.exists():
        return f"{name}: ausente"
    if sha256_of(path) != expected:
        return f"{name}: sha256 diferente do manifesto"
    return None


def build_bundle(  ## Copia as configurações escolhidas do run e grava o manifesto com o sha256 de cada arquivo.
    run_dir: Path, bundle_dir: Path
) -> dict:
    run_dir, bundle_dir = Path(run_dir), Path(bundle_dir)
    run_manifest = json.loads((run_dir / "manifest.json").read_text())
    selection = json.loads((run_dir / "selection_for_pi.json").read_text())["configs"]
    configs = {}
    for entry in selection:
        source = run_dir / "pi" / "configs" / entry["config"]
        files = json.loads((source / "config_manifest.json").read_text())["files"]
        problems = [mismatch(source, source / name, digest) for name, digest in files.items()]
        if any(problems):
            raise BundleError(f"{entry['config']} não confere com o manifesto: {problems}")
        target = bundle_dir / "configs" / entry["config"]
        target.mkdir(parents=True)
        for name in CONFIG_FILES:
            shutil.copy2(source / name, target / name)
        configs[entry["config"]] = {
            **{key: entry[key] for key in ("selector", "model", "k", "reason")},
            "files": {name: sha256_of(target / name) for name in CONFIG_FILES},
        }
    manifest = {
        "run_name": run_manifest["run_name"],
        "commit": run_manifest["commit"],
        "data_sha256": run_manifest["data_sha256"],
        "run_manifest_sha256": sha256_of(run_dir / "manifest.json"),
        "versions": run_manifest["versions"],
        "configs": configs,
    }
    (bundle_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))
    return manifest


def verify_bundle(  ## Os problemas entre os arquivos e o manifesto, inclusive arquivo sobrando; lista vazia = tudo confere.
    bundle_dir: Path,
) -> list[str]:
    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / MANIFEST).read_text())
    listed = {MANIFEST}
    problems = []
    for config, entry in manifest["configs"].items():
        for name, digest in entry["files"].items():
            path = bundle_dir / "configs" / config / name
            listed.add(path.relative_to(bundle_dir).as_posix())
            problems.append(mismatch(bundle_dir, path, digest))
    for path in sorted(bundle_dir.rglob("*")):
        name = path.relative_to(bundle_dir).as_posix()
        if path.is_file() and name not in listed:
            problems.append(f"{name}: fora do manifesto")
    return [problem for problem in problems if problem]


def manifest_digest(  ## O sha256 do manifesto: o único número a conferir por outro caminho, porque o manifesto não se verifica sozinho.
    bundle_dir: Path,
) -> str:
    return sha256_of(Path(bundle_dir) / MANIFEST)
