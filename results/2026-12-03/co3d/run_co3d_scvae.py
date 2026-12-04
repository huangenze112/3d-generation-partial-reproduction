"""Shape SC-VAE round trip on one seed per independent CO3D object."""
from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path


ROOT = Path("/home/ubuntu/repro")
DIRECT = ROOT / "co3d_ovoxel_20261203"
TRELLIS = ROOT / "co3d_trellis_20261203"
OUT = ROOT / "co3d_scvae_20261203"
PYTHON_SC_VAE = ROOT / "trellis2-venv" / "bin" / "python"
PYTHON_METRICS = ROOT / "ar3d-venv" / "bin" / "python"
ROUNDTRIP = ROOT / "TRELLIS.2" / "repro_scvae_shape_roundtrip.py"
METRICS = ROOT / "repro_paper_mesh_distance.py"
CHECKPOINT_ROOT = (Path.home() / ".cache/huggingface/hub/models--microsoft--TRELLIS.2-4B"
                   / "snapshots/af44b45f2e35a493886929c6d786e563ec68364d/ckpts")


def run_logged(cmd: list[str], log: Path) -> float:
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"exit {result.returncode}: {' '.join(cmd)}; see {log}")
    return time.perf_counter() - t0


def main() -> None:
    for path in (DIRECT, TRELLIS, PYTHON_SC_VAE, PYTHON_METRICS, ROUNDTRIP, METRICS,
                 CHECKPOINT_ROOT / "shape_enc_next_dc_f16c32_fp16.safetensors",
                 CHECKPOINT_ROOT / "shape_dec_next_dc_f16c32_fp16.safetensors"):
        if not path.exists():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for direct_summary in sorted(DIRECT.glob("*/seed_42/summary.json")):
        direct = json.loads(direct_summary.read_text())
        if direct.get("status") != "ok":
            continue
        item_id = direct["item_id"]
        ref = TRELLIS / item_id / "seed_42" / "asset.glb"
        for resolution in (256, 512):
            case = OUT / item_id / str(resolution)
            case.mkdir(parents=True, exist_ok=True)
            vxz = direct_summary.parent / str(resolution) / f"teapot_{resolution}.vxz"
            record = {"item_id": item_id, "resolution": resolution, "seed": 42,
                      "direct_md_x1e6": direct[f"md_x1e6_{resolution}"],
                      "direct_fscore": direct[f"fscore_{resolution}"]}
            try:
                record["scvae_seconds"] = run_logged(
                    [str(PYTHON_SC_VAE), str(ROUNDTRIP), "--input", str(vxz),
                     "--output-dir", str(case), "--checkpoint-root", str(CHECKPOINT_ROOT),
                     "--resolution", str(resolution)], case / "scvae.log")
                reconstruction = case / "shape_scvae_reconstruction.ply"
                record["metric_seconds"] = run_logged(
                    [str(PYTHON_METRICS), str(METRICS), "--reference", str(ref),
                     "--prediction", str(reconstruction), "--output", str(case / "paper_geometry_metrics.json"),
                     "--samples", "1000000", "--seed", str(20261203 if resolution == 256 else 20261213)],
                    case / "metrics.log")
                record["latent_tokens"] = json.loads((case / "stats.json").read_text())["latent_tokens"]
                score = json.loads((case / "paper_geometry_metrics.json").read_text())["predictions"][str(reconstruction)]
                record["scvae_md_x1e6"] = score["md_times_1e6"]
                record["scvae_fscore"] = score["fscore"]
                record["status"] = "ok"
            except Exception as exc:
                record["status"] = "error"
                record["error"] = repr(exc)
            (case / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            print("SCVAE_RESULT", json.dumps(record), flush=True)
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
