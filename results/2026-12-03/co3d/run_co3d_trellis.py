"""TRELLIS image-to-3D on a fixed CO3Dv2 real-photo subset.

Run inside the TRELLIS checkout with its environment. The source image for each
sequence is chosen by prepare_co3d_inputs.py; held-out frames are not model input.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import torch
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import postprocessing_utils


ROOT = Path("/home/ubuntu/repro")
INPUTS = ROOT / "co3d_inputs_v2_20261203"
OUT = ROOT / "co3d_trellis_20261203"
SEEDS = (42, 43)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    load_seconds = time.perf_counter() - t0
    print("MODEL_LOAD_SECONDS", load_seconds, flush=True)
    summary = []
    for item in manifest["items"]:
        image_path = INPUTS / item["item_id"] / "input_1024.png"
        image = Image.open(image_path).convert("RGBA")
        for seed in SEEDS:
            dest = OUT / item["item_id"] / f"seed_{seed}"
            dest.mkdir(parents=True, exist_ok=True)
            record = {
                "item_id": item["item_id"], "category": item["category"],
                "input_image_sha256": sha256(image_path), "source_frame": item["source_frame"],
                "model": "microsoft/TRELLIS-image-large", "seed": seed,
                "sparse_structure_steps": 25, "slat_steps": 25,
                "model_load_seconds_shared": load_seconds,
                "glb_simplify": 0.95, "texture_size": 1024,
            }
            try:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    outputs = pipeline.run(
                        image, seed=seed,
                        sparse_structure_sampler_params={"steps": 25},
                        slat_sampler_params={"steps": 25},
                    )
                torch.cuda.synchronize()
                record["inference_seconds"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                glb = postprocessing_utils.to_glb(
                    outputs["gaussian"][0], outputs["mesh"][0],
                    simplify=0.95, texture_size=1024,
                )
                target = dest / "asset.glb"
                glb.export(target)
                torch.cuda.synchronize()
                record["glb_export_seconds"] = time.perf_counter() - t0
                record["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
                record["glb_bytes"] = target.stat().st_size
                record["glb_sha256"] = sha256(target)
                record["status"] = "ok"
                del outputs, glb
            except Exception as exc:
                record["status"] = "error"
                record["error"] = repr(exc)
                import traceback
                traceback.print_exc()
            finally:
                (dest / "stats.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                print("RESULT", json.dumps(record), flush=True)
                summary.append(record)
                gc.collect()
                torch.cuda.empty_cache()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
