"""Render fixed views for paired AR3D and real-photo TRELLIS meshes."""
from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path("/home/ubuntu/repro")
RENDER = ROOT / "3DGen-R1" / "remote_render_rose_evidence.py"
PYTHON = ROOT / "ar3d-venv" / "bin" / "python"


def main() -> None:
    sources = [
        ROOT / "rl_control_20261203" / "paired",
        ROOT / "co3d_trellis_20261203",
    ]
    for source in sources:
        for mesh in sorted(source.glob("**/asset.glb")):
            case = mesh.parent
            output = case / "render"
            label = "_".join(case.relative_to(source).parts)
            if (output / "montage.png").exists():
                continue
            command = [str(PYTHON), str(RENDER), "--input", str(mesh),
                       "--output-dir", str(output), "--label", label]
            with (case / "render.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            print("RENDER", result.returncode, label, flush=True)


if __name__ == "__main__":
    main()
