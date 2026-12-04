"""Matched one-step base vs AR3D-R1 checkpoint inference on fixed prompts/seeds.

Run inside the official 3DGen-R1 checkout, one mode and one model per process.
This is a checkpoint comparison, not a rerun of Hi-GRPO training.
"""
from __future__ import annotations

import argparse
import gc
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

ROOT = Path("/home/ubuntu/repro")
OUT = ROOT / "rl_control_20261203" / "paired"
PREFIX = "Please generate a 3D mesh based on the prompt I provided: "
MODELS = {
    "base": "yejunliang23/ShapeLLM-7B-omni",
    "rl": "IvanTang/3DGen-R1",
}
PROMPTS = {
    "rose": "A deep red rose with smooth, gently curled petals, a long, slender green stem, and a minimalistic form without leaves or thorns.",
    "teapot": "A turquoise ceramic teapot with a curved spout, a C-shaped handle, and an orange lid.",
    "lantern": "A brass lantern with four glass panels, a circular ring on top, and a square base.",
    "cart": "A small wooden cart with four black wheels, an open rectangular cargo bed, and a long front handle.",
}
SEEDS = (42, 43)
GENERATION = {"max_new_tokens": 2048, "top_k": 8192, "top_p": 0.7, "temperature": 0.7}


def outdir(model_key: str, prompt_key: str, seed: int) -> Path:
    path = OUT / model_key / prompt_key / f"seed_{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def run_tokens(model_key: str) -> None:
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from inference import Inference

    repo_id = MODELS[model_key]
    snapshot = Path(snapshot_download(repo_id, local_files_only=True))
    t0 = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(snapshot), torch_dtype="auto", device_map={"": 0}, local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    load_seconds = time.perf_counter() - t0
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.model = model
    runner.processor = processor
    runner.tokenizer = processor.tokenizer
    for prompt_key, description in PROMPTS.items():
        prompt = PREFIX + description
        messages = runner._transform_messages([{"role": "user", "content": [{"text": prompt}]}])
        for seed in SEEDS:
            dest = outdir(model_key, prompt_key, seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            response, _ = runner._generate_tokens(messages, GENERATION)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            tokens = [int(x) for x in re.findall(r"<mesh(\d+)>", response)]
            (dest / "raw_response.txt").write_text(response, encoding="utf-8")
            save_json(dest / "mesh_tokens.json", tokens)
            record = {
                "model_key": model_key, "repo_id": repo_id, "model_snapshot": snapshot.name,
                "official_repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "prompt_key": prompt_key, "description": description, "formatted_prompt": prompt,
                "seed": seed, "generation_parameters": GENERATION,
                "model_load_seconds_shared": load_seconds, "generation_seconds": seconds,
                "token_count": len(tokens), "all_token_ids_valid": all(0 <= x < 8192 for x in tokens),
                "raw_response_sha256": sha256(dest / "raw_response.txt"),
            }
            save_json(dest / "tokens_stats.json", record)
            print("TOKENS_RESULT", json.dumps(record), flush=True)
            if len(tokens) != 1024 or not record["all_token_ids_valid"]:
                raise ValueError(f"{model_key}/{prompt_key}/{seed}: invalid token sequence")


def run_vq(model_key: str) -> None:
    from inference import Inference
    from trellis.models.sparse_structure_vqvae import VQVAE3D

    weight = Path(hf_hub_download("yejunliang23/3DVQVAE", "3DVQVAE.bin", local_files_only=True))
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.vqvae = VQVAE3D(num_embeddings=8192).eval()
    runner.vqvae.load_state_dict(torch.load(weight, map_location="cpu"))
    runner.vqvae = runner.vqvae.cuda()
    for prompt_key in PROMPTS:
        for seed in SEEDS:
            dest = outdir(model_key, prompt_key, seed)
            tokens = json.loads((dest / "mesh_tokens.json").read_text(encoding="utf-8"))
            t0 = time.perf_counter()
            with torch.no_grad():
                coords = runner._decode_mesh(torch.tensor(tokens).unsqueeze(0))
            torch.cuda.synchronize()
            arr = coords.detach().cpu().numpy()
            np.save(dest / "sparse_coords.npy", arr, allow_pickle=False)
            record = {
                "model_key": model_key, "prompt_key": prompt_key, "seed": seed,
                "vq_model": "yejunliang23/3DVQVAE", "vq_checkpoint_sha256": sha256(weight),
                "sparse_coord_shape": list(arr.shape), "unique_sparse_coords": int(len(np.unique(arr, axis=0))),
                "seconds": time.perf_counter() - t0, "coords_sha256": sha256(dest / "sparse_coords.npy"),
            }
            save_json(dest / "vq_stats.json", record)
            print("VQ_RESULT", json.dumps(record), flush=True)


def run_surface(model_key: str) -> None:
    from trellis.pipelines import TrellisTextTo3DPipeline
    from trellis.utils import postprocessing_utils

    pipeline_path = ROOT / "3DGen-R1" / "ar3d_trellis_local"
    t0 = time.perf_counter()
    pipeline = TrellisTextTo3DPipeline.from_pretrained(str(pipeline_path))
    pipeline.to("cuda")
    load_seconds = time.perf_counter() - t0
    for prompt_key, description in PROMPTS.items():
        prompt = PREFIX + description
        for seed in SEEDS:
            dest = outdir(model_key, prompt_key, seed)
            arr = np.load(dest / "sparse_coords.npy", allow_pickle=False)
            coords = torch.from_numpy(arr).cuda()
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                cond = pipeline.get_cond([prompt])
                slat = pipeline.sample_slat(cond, coords)
                outputs = pipeline.decode_slat(slat, ["mesh", "gaussian"])
            torch.cuda.synchronize()
            generation_seconds = time.perf_counter() - t0
            t0 = time.perf_counter()
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0], outputs["mesh"][0], simplify=0.95, texture_size=1024
            )
            target = dest / "asset.glb"
            glb.export(target)
            torch.cuda.synchronize()
            record = {
                "model_key": model_key, "prompt_key": prompt_key, "seed": seed,
                "surface_pipeline": str(pipeline_path),
                "pipeline_config_sha256": sha256(pipeline_path / "pipeline.json"),
                "pipeline_load_seconds_shared": load_seconds,
                "surface_generation_seconds": generation_seconds,
                "glb_export_seconds": time.perf_counter() - t0,
                "input_sparse_coords": len(arr), "glb_bytes": target.stat().st_size,
                "glb_sha256": sha256(target),
            }
            save_json(dest / "surface_stats.json", record)
            print("SURFACE_RESULT", json.dumps(record), flush=True)
            del arr, coords, cond, slat, outputs, glb
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("tokens", "vq", "surface"))
    parser.add_argument("model_key", choices=MODELS)
    args = parser.parse_args()
    globals()[f"run_{args.mode}"](args.model_key)
