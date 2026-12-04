"""Render representative direct and learned shape reconstructions."""
from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path("/home/ubuntu/repro")
DIRECT = ROOT / "co3d_ovoxel_20261203"
SCVAE = ROOT / "co3d_scvae_20261203"
RENDER = ROOT / "render_y_up_mesh.py"
PYTHON = ROOT / "ar3d-venv" / "bin" / "python"
ITEMS = ("bottle_618_100690_201667", "toybus_592_89246_179000", "plant_247_26441_50907")


def main() -> None:
    for item_id in ITEMS:
        for resolution in (256, 512):
            candidates = (
                ("direct", DIRECT / item_id / "seed_42" / str(resolution) / f"teapot_{resolution}.ply"),
                ("scvae", SCVAE / item_id / str(resolution) / "shape_scvae_reconstruction.ply"),
            )
            for label, source in candidates:
                out = SCVAE / "evidence_renders" / item_id / str(resolution) / label
                command = [str(PYTHON), str(RENDER), "--input", str(source),
                           "--output-dir", str(out), "--label", f"{item_id}_{resolution}_{label}"]
                out.mkdir(parents=True, exist_ok=True)
                with (out / "render.log").open("w", encoding="utf-8") as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                print("RENDER", item_id, resolution, label, result.returncode, flush=True)


if __name__ == "__main__":
    main()
