import json

import pytest

from conftest import write_run
from edge_bench.bundle import (
    CONFIG_FILES,
    MANIFEST,
    BundleError,
    build_bundle,
    manifest_digest,
    sha256_of,
    verify_bundle,
)

PIPELINE = "configs/LowVariance__DecisionTree/pipeline.joblib"


def test_build_bundle_copies_the_selected_configs_with_only_the_files_the_device_needs(
    run_dir, tmp_path
):
    manifest = build_bundle(run_dir, tmp_path / "bundle")

    assert sorted(manifest["configs"]) == [
        "LowVariance__DecisionTree",
        "MutualInformation-k5__DecisionTree",
    ]
    for config in manifest["configs"]:
        copied = sorted(path.name for path in (tmp_path / "bundle" / "configs" / config).iterdir())
        assert copied == sorted(CONFIG_FILES)


def test_bundle_manifest_records_the_run_the_hashes_and_the_versions(run_dir, bundle_dir):
    manifest = json.loads((bundle_dir / MANIFEST).read_text())

    assert manifest["run_name"] == "run"
    assert manifest["run_manifest_sha256"] == sha256_of(run_dir / "manifest.json")
    assert {"python", "numpy", "scikit-learn"} <= set(manifest["versions"])
    entry = manifest["configs"]["LowVariance__DecisionTree"]
    assert entry["reason"] == "chosen_by_rule"
    assert entry["files"]["pipeline.joblib"] == sha256_of(bundle_dir / PIPELINE)


def test_verify_bundle_accepts_an_untouched_bundle(bundle_dir):
    assert verify_bundle(bundle_dir) == []


def flip_a_byte(bundle_dir):
    path = bundle_dir / PIPELINE
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


def delete_a_file(bundle_dir):
    (bundle_dir / PIPELINE).unlink()


def add_a_file(bundle_dir):
    (bundle_dir / "configs" / "LowVariance__DecisionTree" / "old_model.pkl").write_bytes(b"x")


@pytest.mark.parametrize(
    ("tamper", "expected"),
    [
        (flip_a_byte, f"{PIPELINE}: sha256 diferente do manifesto"),
        (delete_a_file, f"{PIPELINE}: ausente"),
        (add_a_file, "configs/LowVariance__DecisionTree/old_model.pkl: fora do manifesto"),
    ],
    ids=["changed", "missing", "extra"],
)
def test_bundle_detects_tampering(bundle_dir, tamper, expected):
    tamper(bundle_dir)

    assert verify_bundle(bundle_dir) == [expected]


def test_build_bundle_refuses_a_source_that_no_longer_matches_its_own_manifest(run_dir, tmp_path):
    source = run_dir / "pi" / "configs" / "LowVariance__DecisionTree" / "X_test.npy"
    source.write_bytes(source.read_bytes() + b"\0")

    with pytest.raises(BundleError, match="X_test.npy: sha256 diferente"):
        build_bundle(run_dir, tmp_path / "bundle")


def test_manifest_digest_changes_when_the_manifest_does(bundle_dir):
    before = manifest_digest(bundle_dir)
    manifest = json.loads((bundle_dir / MANIFEST).read_text())
    manifest["versions"]["scikit-learn"] = "0.0.0"
    (bundle_dir / MANIFEST).write_text(json.dumps(manifest, indent=2))

    assert manifest_digest(bundle_dir) != before


def test_write_run_builds_only_the_requested_configs(tmp_path):
    run_dir = write_run(tmp_path, ("LowVariance__DecisionTree",))

    assert [path.name for path in (run_dir / "pi" / "configs").iterdir()] == [
        "LowVariance__DecisionTree"
    ]
