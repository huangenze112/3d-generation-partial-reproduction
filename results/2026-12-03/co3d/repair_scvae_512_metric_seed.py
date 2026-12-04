"""Recompute 512³ SC-VAE metrics with the matching direct-conversion sample seed."""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path


ROOT = Path("/home/ubuntu/repro")
DIRECT = ROOT / "co3d_ovoxel_20261203"
SCVAE = ROOT / "co3d_scvae_20261203"
TRELLIS = ROOT / "co3d_trellis_20261203"
PYTHON = ROOT / "ar3d-venv" / "bin" / "python"
METRIC = ROOT / "repro_paper_mesh_distance.py"


def main() -> None:
    records = json.loads((SCVAE / "summary.json").read_text())
    for record in records:
        if record["resolution"] != 512 or record["status"] != "ok":
            continue
        item_id = record["item_id"]
        case = SCVAE / item_id / "512"
        ref = TRELLIS / item_id / "seed_42" / "asset.glb"
        pred = case / "shape_scvae_reconstruction.ply"
        output = case / "paper_geometry_metrics.json"
        command = [str(PYTHON), str(METRIC), "--reference", str(ref),
                   "--prediction", str(pred), "--output", str(output),
                   "--samples", "1000000", "--seed", "20261213"]
        with (case / "metrics_matched_seed.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        score = json.loads(output.read_text())["predictions"][str(pred)]
        record["scvae_md_x1e6"] = score["md_times_1e6"]
        record["scvae_fscore"] = score["fscore"]
        record["metric_sample_seed"] = 20261213
        (case / "summary.json").write_text(json.dumps(record, indent=2))
        print("UPDATED", item_id, record["scvae_md_x1e6"], record["scvae_fscore"], flush=True)
    for record in records:
        if record["resolution"] == 256:
            record["metric_sample_seed"] = 20261203
            case = SCVAE / record["item_id"] / "256"
            (case / "summary.json").write_text(json.dumps(record, indent=2))
    (SCVAE / "summary.json").write_text(json.dumps(records, indent=2))
    fields = sorted({key for record in records for key in record})
    with (SCVAE / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
