"""Predict the holdout with 19th .tfpb models through 19th's Python SDK (tfp_sdk).

From December 2026, 19th serves models as .tfpb files in a signed archive (models.zip, from
get_model or request_download with format tfpb) instead of the legacy bundle with predict.py.
This script checks the archive against get_model's SHA-256 and every model file against the
archive manifest, unpacks each model to benchmark/<dataset>/models/train_<size>_<mode>_<variant>[_v<release>]/,
and writes the same prediction files as `nineteenth_workflow.py predict`, so `benchmark_services.py
score` works unchanged. Checked on fraud 1,000 standard (0.12): predictions match the legacy npz
bundle to within 1.2e-7.

The SDK wheel is not on PyPI. Get it with the 19th MCP tool get_runtimes (Python / macOS ARM64),
check its SHA-256 against get_runtimes, save it under sdk/wheels/ and pass it with `--with`:

  uv run --with sdk/wheels/tfp_sdk-0.17.0-py3-none-macosx_11_0_arm64.whl python predict_tfpb.py \\
    --dataset fraud --size 200000 --mode ultra --release 0.12 \\
    --archive models.zip --expected-sha256 <sha256 from get_model or get_download>
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark_services import DATASETS, MODEL_VARIANTS, TRAINING_MODES, DatasetConfig, load_holdout, release_suffix
from tfp_sdk import Model

MANIFEST_NAME = "model-download-manifest.v1.json"
SUPPORTED_RUNTIME_APIS = {f"tfp-runtime-0.{minor}" for minor in range(6, 18)}
BATCH_SIZE = 4096


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unpack_models(
    config: DatasetConfig, size: int, mode: str, release: str | None, archive_path: Path
) -> dict[str, Path]:
    """Verify every manifest file, then copy each models/<variant>.tfpb to its model folder."""
    unpacked = {}
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read(MANIFEST_NAME))
        for entry in manifest["files"]:
            content = archive.read(entry["path"])
            actual = "sha256:" + hashlib.sha256(content).hexdigest()
            if actual != entry["sha256"] or len(content) != entry["size_bytes"]:
                raise ValueError(f"{entry['path']} does not match the archive manifest")
            path = Path(entry["path"])
            if path.parent.name != "models" or path.suffix != ".tfpb":
                continue
            variant = path.stem
            if variant not in MODEL_VARIANTS:
                raise ValueError(f"Unknown model variant in archive: {variant}")
            model_directory = config.directory / "models" / f"train_{size}_{mode}_{variant}{release_suffix(release)}"
            model_directory.mkdir(parents=True, exist_ok=True)
            target = model_directory / "model.tfpb"
            target.write_bytes(content)
            unpacked[variant] = target
    if not unpacked:
        raise ValueError(f"No .tfpb model in {archive_path}")
    return unpacked


def predict_holdout(config: DatasetConfig, model_path: Path, holdout: pd.DataFrame) -> np.ndarray:
    """Event probabilities for the holdout rows, in row order."""
    rows = holdout[config.features].copy()
    for column in rows.columns:
        if rows[column].dtype == bool:
            rows[column] = rows[column].astype(int)
    records = json.loads(rows.to_json(orient="records"))
    with Model.load_file(str(model_path)) as model:
        info = model.info
        runtime_api = info.get("serving_contract", {}).get("runtime_api")
        if not info.get("self_contained") or runtime_api not in SUPPORTED_RUNTIME_APIS:
            raise ValueError(f"{model_path}: unsupported serving contract {runtime_api}")
        probabilities = [
            row["event_probability"]
            for batch in model.predict_batches(records, batch_size=BATCH_SIZE)
            for row in batch["predictions"]
        ]
    if len(probabilities) != len(holdout):
        raise ValueError(f"{model_path}: {len(probabilities)} predictions for {len(holdout)} rows")
    return np.array(probabilities, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--mode", choices=TRAINING_MODES, required=True)
    parser.add_argument("--release", help="19th release, e.g. 0.12; omit for the original runs")
    parser.add_argument("--archive", type=Path, required=True, help="models.zip from get_model or get_download")
    parser.add_argument("--expected-sha256", required=True)
    arguments = parser.parse_args()
    config = DATASETS[arguments.dataset]
    actual = file_sha256(arguments.archive)
    if actual != arguments.expected_sha256:
        raise ValueError(f"Archive checksum {actual} does not match the expected {arguments.expected_sha256}")
    models = unpack_models(config, arguments.size, arguments.mode, arguments.release, arguments.archive)
    holdout = load_holdout(config)
    config.predictions_directory.mkdir(parents=True, exist_ok=True)
    for variant, model_path in sorted(models.items()):
        probabilities = predict_holdout(config, model_path, holdout)
        output_path = config.service_predictions_path(arguments.size, arguments.mode, variant, arguments.release)
        pd.DataFrame({"id": holdout["id"], "probability": probabilities}).to_csv(output_path, index=False)
        print(f"  Saved {output_path}")


if __name__ == "__main__":
    main()
