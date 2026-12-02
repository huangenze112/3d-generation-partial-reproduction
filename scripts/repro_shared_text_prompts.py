"""Small common-prompt TRELLIS-text / public one-step AR3D-R1 comparison.

Run one mode per process to keep model memory separate. Teapot was run earlier;
this adds lantern and cart under the same wording and seed. It is not an RL
ablation, since the bases and generation pipelines differ.
"""
import os
os.environ["ATTN_BACKEND"] = "xformers"
os.environ["SPCONV_ALGO"] = "native"

import argparse
import json
import re
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path("/home/ubuntu/repro")
OUT = ROOT / "shared_text_prompts_20261201"
PROMPTS = {
    "lantern": "A brass lantern with four glass panels, a circular ring on top, and a square base.",
    "cart": "A small wooden cart with four black wheels, an open rectangular cargo bed, and a long front handle.",
}
PREFIX = "Please generate a 3D mesh based on the prompt I provided: "
SEED = 42


def text_pipeline(output_dir):
    from trellis.pipelines import TrellisTextTo3DPipeline

    config = json.loads((ROOT / "3DGen-R1/ar3d_trellis_local/pipeline.json").read_text())
    text_root = Path(snapshot_download("microsoft/TRELLIS-text-xlarge", local_files_only=True))
    for key in ("sparse_structure_flow_model", "slat_flow_model"):
        config["args"]["models"][key] = str(text_root / config["args"]["models"][key])
    config_dir = output_dir / "local_pipeline"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "pipeline.json").write_text(json.dumps(config))
    pipeline = TrellisTextTo3DPipeline.from_pretrained(str(config_dir))
    pipeline.cuda()
    return pipeline


def run_trellis():
    from trellis.utils import postprocessing_utils

    output_dir = OUT / "trellis"
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipeline = text_pipeline(output_dir)
    load_seconds = time.perf_counter() - t0
    for name, description in PROMPTS.items():
        prompt = PREFIX + description
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = pipeline.run(prompt, seed=SEED,
                                   sparse_structure_sampler_params={"steps": 25},
                                   slat_sampler_params={"steps": 25})
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 2**30
        t0 = time.perf_counter()
        glb = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0],
                                          simplify=.95, texture_size=1024)
        dest = output_dir / f"{name}.glb"
        glb.export(str(dest))
        export_seconds = time.perf_counter() - t0
        stats = dict(model="microsoft/TRELLIS-text-xlarge", prompt=prompt, seed=SEED,
                     sparse_steps=25, slat_steps=25, one_time_load_seconds=load_seconds,
                     inference_seconds=inference_seconds,
                     glb_export_seconds=export_seconds,
                     peak_allocated_gib=peak_gib, glb_bytes=dest.stat().st_size)
        (output_dir / f"{name}_stats.json").write_text(json.dumps(stats, indent=2))
        print("TRELLIS_RESULT", name, json.dumps(stats), flush=True)
        del outputs, glb
        torch.cuda.empty_cache()


def run_ar_tokens():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from inference import Inference

    output_dir = OUT / "ar3d"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = snapshot_download("IvanTang/3DGen-R1", local_files_only=True)
    t0 = time.perf_counter()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype="auto", device_map={"": 0}, local_files_only=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    load_seconds = time.perf_counter() - t0
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.model, runner.processor, runner.tokenizer = model, processor, processor.tokenizer
    for name, description in PROMPTS.items():
        prompt = PREFIX + description
        torch.manual_seed(SEED)
        messages = runner._transform_messages([{"role": "user", "content": [{"text": prompt}]}])
        t0 = time.perf_counter()
        response, _ = runner._generate_tokens(
            messages, {"max_new_tokens": 2048, "top_k": 8192,
                       "top_p": 0.7, "temperature": 0.7})
        seconds = time.perf_counter() - t0
        tokens = [int(x) for x in re.findall(r"<mesh(\d+)>", response)]
        (output_dir / f"{name}_response.txt").write_text(response)
        stats = dict(model="IvanTang/3DGen-R1 one-step", prompt=prompt, seed=SEED,
                     one_time_load_seconds=load_seconds, generate_seconds=seconds,
                     mesh_tokens=len(tokens), valid_token_ids=all(0 <= x < 8192 for x in tokens))
        (output_dir / f"{name}_tokens_stats.json").write_text(json.dumps(stats, indent=2))
        print("AR_TOKENS", name, json.dumps(stats), flush=True)


def run_ar_vq():
    from inference import Inference
    from trellis.models.sparse_structure_vqvae import VQVAE3D

    output_dir = OUT / "ar3d"
    runner = Inference.__new__(Inference)
    runner.device = torch.device("cuda")
    runner.vqvae = VQVAE3D(num_embeddings=8192).eval()
    weight = hf_hub_download("yejunliang23/3DVQVAE", "3DVQVAE.bin", local_files_only=True)
    runner.vqvae.load_state_dict(torch.load(weight, map_location="cpu"))
    runner.vqvae = runner.vqvae.cuda()
    for name in PROMPTS:
        response = (output_dir / f"{name}_response.txt").read_text()
        tokens = [int(x) for x in re.findall(r"<mesh(\d+)>", response)]
        if len(tokens) != 1024:
            raise ValueError(f"{name}: expected 1024 mesh tokens, got {len(tokens)}")
        t0 = time.perf_counter()
        with torch.no_grad():
            coords = runner._decode_mesh(torch.tensor(tokens).unsqueeze(0))
        seconds = time.perf_counter() - t0
        torch.save(coords.cpu(), output_dir / f"{name}_coords.pt")
        print("AR_VQ", name, len(coords), seconds, flush=True)


def run_ar_surface():
    from trellis.utils import postprocessing_utils

    output_dir = OUT / "ar3d"
    pipeline = text_pipeline(output_dir)
    for name, description in PROMPTS.items():
        prompt = PREFIX + description
        coords = torch.load(output_dir / f"{name}_coords.pt",
                            map_location="cpu", weights_only=True).cuda()
        torch.manual_seed(SEED)
        t0 = time.perf_counter()
        with torch.no_grad():
            cond = pipeline.get_cond([prompt])
            slat = pipeline.sample_slat(cond, coords)
            outputs = pipeline.decode_slat(slat, ["mesh", "gaussian"])
        generation_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        glb = postprocessing_utils.to_glb(outputs["gaussian"][0], outputs["mesh"][0],
                                          simplify=.95, texture_size=1024)
        dest = output_dir / f"{name}.glb"
        glb.export(str(dest))
        stats = dict(model="IvanTang/3DGen-R1 one-step + public TRELLIS text decoder",
                     prompt=prompt, seed=SEED, sparse_coords=len(coords),
                     surface_generation_seconds=generation_seconds,
                     export_seconds=time.perf_counter() - t0, glb_bytes=dest.stat().st_size)
        (output_dir / f"{name}_surface_stats.json").write_text(json.dumps(stats, indent=2))
        print("AR_SURFACE", name, json.dumps(stats), flush=True)
        del coords, cond, slat, outputs, glb
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("trellis", "ar_tokens", "ar_vq", "ar_surface"))
    mode = parser.parse_args().mode
    globals()[f"run_{mode}"]()
