"""Cross-check local CO3D photo, TRELLIS, O-Voxel and SC-VAE records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "co3d_inputs_v2_20261203"
TRELLIS = HERE / "co3d_trellis_20261203"
DIRECT = HERE / "co3d_ovoxel_20261203"
SCVAE = HERE / "co3d_scvae_20261203"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    manifest = load(INPUTS / "manifest.json")
    items = manifest["items"]
    checks = []
    for item in items:
        item_id = item["item_id"]
        photo = INPUTS / item_id / "input_1024.png"
        checks.append((item_id, "input hash", digest(photo) == item["prepared_input_sha256"]))
        for seed in (42, 43):
            asset = TRELLIS / item_id / f"seed_{seed}" / "asset.glb"
            t = load(asset.with_name("stats.json"))
            d = load(DIRECT / item_id / f"seed_{seed}" / "summary.json")
            checks.append((item_id, f"seed {seed} TRELLIS", t["status"] == "ok" and
                           t["input_image_sha256"] == item["prepared_input_sha256"] and
                           digest(asset) == t["glb_sha256"] == d["input_glb_sha256"]))
            checks.append((item_id, f"seed {seed} direct", d["status"] == "ok"))
            metrics = load(DIRECT / item_id / f"seed_{seed}" / "paper_geometry_metrics.json")
            for resolution in (256, 512):
                vxz = DIRECT / item_id / f"seed_{seed}" / str(resolution) / f"teapot_{resolution}.vxz"
                remote_pred = str(vxz).replace(str(HERE), "/home/ubuntu/repro").replace(".vxz", ".ply").replace("\\", "/")
                score = metrics["predictions"][remote_pred]
                checks.append((item_id, f"seed {seed} direct {resolution}", vxz.stat().st_size == d[f"vxz_{resolution}_bytes"] and
                               score["md_times_1e6"] == d[f"md_x1e6_{resolution}"] and
                               score["fscore"] == d[f"fscore_{resolution}"]))
        for resolution in (256, 512):
            case = SCVAE / item_id / str(resolution)
            s = load(case / "summary.json")
            metric = load(case / "paper_geometry_metrics.json")
            remote_ply = f"/home/ubuntu/repro/co3d_scvae_20261203/{item_id}/{resolution}/shape_scvae_reconstruction.ply"
            score = metric["predictions"][remote_ply]
            checks.append((item_id, f"SCVAE {resolution}", s["status"] == "ok" and
                           metric["seed"] == s["metric_sample_seed"] == (20261203 if resolution == 256 else 20261213) and
                           score["md_times_1e6"] == s["scvae_md_x1e6"] and
                           score["fscore"] == s["scvae_fscore"] and
                           (case / "shape_latent.npz").exists()))
    result = {"n_objects": len(items), "n_checks": len(checks),
              "n_passed": sum(ok for _, _, ok in checks),
              "failed": [{"item_id": item_id, "check": check} for item_id, check, ok in checks if not ok]}
    (HERE / "evidence_chain_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
