"""Convert TRELLIS outputs to O-Voxel at 256³/512³ and measure mesh error."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path


ROOT = Path("/home/ubuntu/repro")
SOURCE = ROOT / "co3d_trellis_20261203"
OUT = ROOT / "co3d_ovoxel_20261203"
PYTHON_CONVERT = ROOT / "trellis2-venv" / "bin" / "python"
PYTHON_METRICS = ROOT / "ar3d-venv" / "bin" / "python"
CONVERT = ROOT / "TRELLIS.2" / "o-voxel" / "examples" / "repro_custom_ovoxel.py"
METRICS = ROOT / "repro_paper_mesh_distance.py"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run_logged(cmd: list[str], log: Path) -> float:
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {' '.join(cmd)}; see {log}")
    return time.perf_counter() - t0


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    for needed in (PYTHON_CONVERT, PYTHON_METRICS, CONVERT, METRICS):
        if not needed.exists():
            raise FileNotFoundError(needed)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for stats_file in sorted(SOURCE.glob("*/seed_*/stats.json")):
        generated = json.loads(stats_file.read_text())
        if generated.get("status") != "ok":
            continue
        input_glb = stats_file.with_name("asset.glb")
        case_dir = OUT / generated["item_id"] / f"seed_{generated['seed']}"
        case_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "item_id": generated["item_id"], "category": generated["category"],
            "seed": generated["seed"], "input_glb_sha256": sha256(input_glb),
        }
        try:
            converted = {}
            for resolution in (256, 512):
                dest = case_dir / str(resolution)
                dest.mkdir(exist_ok=True)
                seconds = run_logged(
                    [str(PYTHON_CONVERT), str(CONVERT), "--input", str(input_glb),
                     "--output-dir", str(dest), "--resolution", str(resolution)],
                    dest / "conversion.log",
                )
                converted[resolution] = dest / f"teapot_{resolution}.ply"
                record[f"conversion_{resolution}_seconds"] = seconds
                record[f"vxz_{resolution}_bytes"] = (dest / f"teapot_{resolution}.vxz").stat().st_size
            metric_file = case_dir / "paper_geometry_metrics.json"
            record["metrics_seconds"] = run_logged(
                [str(PYTHON_METRICS), str(METRICS), "--reference", str(input_glb),
                 "--prediction", str(converted[256]), "--prediction", str(converted[512]),
                 "--output", str(metric_file), "--samples", "1000000", "--seed", "20261203"],
                case_dir / "metrics.log",
            )
            scores = json.loads(metric_file.read_text())["predictions"]
            for resolution in (256, 512):
                record[f"md_x1e6_{resolution}"] = scores[str(converted[resolution])]["md_times_1e6"]
                record[f"fscore_{resolution}"] = scores[str(converted[resolution])]["fscore"]
            record["status"] = "ok"
        except Exception as exc:
            record["status"] = "error"
            record["error"] = repr(exc)
        (case_dir / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("CASE_RESULT", json.dumps(record), flush=True)
        records.append(record)
    (OUT / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if records:
        fields = sorted({key for record in records for key in record})
        with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
