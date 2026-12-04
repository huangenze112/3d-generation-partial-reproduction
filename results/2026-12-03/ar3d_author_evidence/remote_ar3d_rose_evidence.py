"""Stage-by-stage public AR3D-R1 inference on the repository's rose example.

Run each mode in a separate process inside the author's 3DGen-R1 checkout.
The official example CSV provides the text and reference asset. The public
one-step checkpoint is used for mesh tokens, then the repo VQ decoder and its
TRELLIS text pipeline produce the surface GLB.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download


REPO = Path(__file__).resolve().parent
OUT_ROOT = Path("/home/ubuntu/repro/ar3d_evidence_20261203")
PREFIX = "Please generate a 3D mesh based on the prompt I provided: "
PARAMS = {"max_new_tokens": 2048, "top_k": 8192, "top_p": 0.7, "temperature": 0.7}


def example():
    with (REPO / "example/example.csv").open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    text = ast.literal_eval(row["prompt"])[0]
    return row["sha256"], text


def put_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_tokens(seed, dest):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from inference import Inference

    sample_id, text = example()
    prompt = PREFIX + text
    model_path = Path(snapshot_download("IvanTang/3DGen-R1", local_files_only=True))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(model_path), torch_dtype="auto", device_map={"": 0}, local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    load_sec = time.perf_counter() - t0
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.model = model
    runner.processor = processor
    runner.tokenizer = processor.tokenizer
    messages = runner._transform_messages([{"role": "user", "content": [{"text": prompt}]}])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    response, _ = runner._generate_tokens(messages, PARAMS)
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    tokens = [int(x) for x in re.findall(r"<mesh(\d+)>", response)]
    (dest / "raw_response.txt").write_text(response, encoding="utf-8")
    put_json(dest / "mesh_tokens.json", tokens)
    assert len(tokens) == 1024, f"Expected 1024 mesh tokens, got {len(tokens)}"
    assert all(0 <= x < 8192 for x in tokens)
    stats = {
        "stage": "one_step_mesh_tokens", "author_example_id": sample_id,
        "source_prompt_file": "example/example.csv", "description": text, "formatted_prompt": prompt,
        "seed": seed, "model": "IvanTang/3DGen-R1", "model_snapshot": model_path.name,
        "repository_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "generation_parameters": PARAMS, "model_load_seconds": load_sec,
        "token_generation_seconds": sec, "mesh_token_count": len(tokens),
        "unique_mesh_token_ids": len(set(tokens)), "min_token_id": min(tokens),
        "max_token_id": max(tokens), "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "raw_response_sha256": sha256(dest / "raw_response.txt"),
    }
    put_json(dest / "tokens_stats.json", stats)
    print("TOKENS_RESULT", json.dumps(stats), flush=True)


def run_vq(seed, dest):
    from inference import Inference
    from trellis.models.sparse_structure_vqvae import VQVAE3D

    tokens = json.loads((dest / "mesh_tokens.json").read_text())
    assert len(tokens) == 1024 and all(0 <= x < 8192 for x in tokens)
    weight = Path(hf_hub_download("yejunliang23/3DVQVAE", "3DVQVAE.bin", local_files_only=True))
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.vqvae = VQVAE3D(num_embeddings=8192).eval()
    runner.vqvae.load_state_dict(torch.load(weight, map_location="cpu"))
    runner.vqvae = runner.vqvae.cuda()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        coords = runner._decode_mesh(torch.tensor(tokens).unsqueeze(0))
    torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    arr = coords.detach().cpu().numpy()
    np.save(dest / "sparse_coords.npy", arr, allow_pickle=False)
    put_json(dest / "vq_stats.json", {
        "stage": "VQ_decode_to_sparse_structure", "seed": seed,
        "vq_model": "yejunliang23/3DVQVAE", "vq_checkpoint_sha256": sha256(weight),
        "input_mesh_tokens": len(tokens), "sparse_coord_shape": list(arr.shape),
        "sparse_coord_min": arr.min(axis=0).tolist(), "sparse_coord_max": arr.max(axis=0).tolist(),
        "unique_sparse_coords": int(len(np.unique(arr, axis=0))),
        "decode_seconds": sec, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "sparse_coords_sha256": sha256(dest / "sparse_coords.npy"),
    })
    print("VQ_RESULT", json.dumps(json.loads((dest / "vq_stats.json").read_text())), flush=True)


def run_surface(seed, dest):
    import trimesh
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils

    _, text = example()
    prompt = PREFIX + text
    arr = np.load(dest / "sparse_coords.npy", allow_pickle=False)
    coords = torch.from_numpy(arr).cuda()
    pipeline_path = REPO / "ar3d_trellis_local"
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pipeline = TrellisTextTo3DPipeline.from_pretrained(str(pipeline_path))
    pipeline.to("cuda")
    load_sec = time.perf_counter() - t0
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        cond = pipeline.get_cond([prompt])
        slat = pipeline.sample_slat(cond, coords)
        outputs = pipeline.decode_slat(slat, ["mesh", "gaussian"])
    torch.cuda.synchronize()
    generation_sec = time.perf_counter() - t0
    raw_mesh = outputs["mesh"][0]
    raw_ply = dest / "surface_before_export.ply"
    trimesh.Trimesh(vertices=raw_mesh.vertices.cpu().numpy(), faces=raw_mesh.faces.cpu().numpy(), process=False).export(raw_ply)
    t0 = time.perf_counter()
    glb = postprocessing_utils.to_glb(outputs["gaussian"][0], raw_mesh,
                                      simplify=0.95, texture_size=1024, verbose=True)
    glb_path = dest / "generated_rose.glb"
    glb.export(glb_path)
    export_sec = time.perf_counter() - t0
    mesh = trimesh.load(glb_path, force="mesh", process=False)
    stats = {
        "stage": "TRELLIS_text_conditioned_surface_and_GL B_export".replace(" ", ""),
        "seed": seed, "prompt": prompt, "input_sparse_coords": len(arr),
        "surface_pipeline": str(pipeline_path), "pipeline_config_sha256": sha256(pipeline_path / "pipeline.json"),
        "pipeline_load_seconds": load_sec, "surface_generation_seconds": generation_sec,
        "GLB_export_seconds": export_sec, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "raw_surface_vertices": len(raw_mesh.vertices), "raw_surface_faces": len(raw_mesh.faces),
        "exported_vertices": len(mesh.vertices), "exported_faces": len(mesh.faces),
        "GLB_bytes": glb_path.stat().st_size, "GLB_sha256": sha256(glb_path),
        "raw_surface_sha256": sha256(raw_ply),
    }
    put_json(dest / "surface_stats.json", stats)
    print("SURFACE_RESULT", json.dumps(stats), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("tokens", "vq", "surface"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    dest = OUT_ROOT / f"rose_seed{args.seed}"
    dest.mkdir(parents=True, exist_ok=True)
    globals()[f"run_{args.mode}"](args.seed, dest)


if __name__ == "__main__":
    main()
