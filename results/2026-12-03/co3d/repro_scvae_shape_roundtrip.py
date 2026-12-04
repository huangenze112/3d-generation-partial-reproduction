"""Run the official TRELLIS.2 shape SC-VAE on a locally converted O-Voxel asset.

This tests shape reconstruction only. It does not run image conditioning,
texture SC-VAE, or the full three-stage generative pipeline.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import o_voxel
import torch
import trimesh

import trellis2.models as models
import trellis2.modules.sparse as sp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    coords, attr = o_voxel.io.read_vxz(str(args.input), num_threads=4)
    # The public mesh converter stores this field as "dual_vertices"; the
    # training data encoder uses "vertices" for the same 3-channel quantity.
    dual_vertices = attr.get("dual_vertices", attr.get("vertices"))
    if dual_vertices is None:
        raise KeyError(f"No dual vertex field in VXZ: {list(attr)}")
    vertices = sp.SparseTensor(
        (dual_vertices / 255.0).float(),
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
    )
    intersected = vertices.replace(torch.cat([
        attr["intersected"] % 2,
        attr["intersected"] // 2 % 2,
        attr["intersected"] // 4 % 2,
    ], dim=-1).bool())
    read_seconds = time.perf_counter() - t0
    print("INPUT_READY", len(coords), round(read_seconds, 3), flush=True)

    enc_path = args.checkpoint_root / "shape_enc_next_dc_f16c32_fp16"
    dec_path = args.checkpoint_root / "shape_dec_next_dc_f16c32_fp16"
    t0 = time.perf_counter()
    encoder = models.from_pretrained(str(enc_path)).eval().cuda()
    decoder = models.from_pretrained(str(dec_path)).eval().cuda()
    decoder.set_resolution(args.resolution)
    load_seconds = time.perf_counter() - t0
    print("MODELS_READY", round(load_seconds, 3), flush=True)

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        t0 = time.perf_counter()
        z = encoder(vertices.cuda(), intersected.cuda())
        torch.cuda.synchronize()
        encode_seconds = time.perf_counter() - t0
        print("ENCODED", len(z.feats), round(encode_seconds, 3), flush=True)

        t0 = time.perf_counter()
        meshes = decoder(z)
        torch.cuda.synchronize()
        decode_seconds = time.perf_counter() - t0
        mesh = meshes[0]
        print("DECODED", len(mesh.vertices), len(mesh.faces), round(decode_seconds, 3), flush=True)

    latent_path = args.output_dir / "shape_latent.npz"
    np.savez_compressed(
        latent_path,
        feats=z.feats.cpu().numpy().astype(np.float32),
        coords=z.coords[:, 1:].cpu().numpy().astype(np.uint8),
    )
    mesh_path = args.output_dir / "shape_scvae_reconstruction.ply"
    trimesh.Trimesh(
        vertices=mesh.vertices.cpu().numpy(),
        faces=mesh.faces.cpu().numpy(),
        process=False,
    ).export(mesh_path)
    stats = {
        "input": str(args.input),
        "resolution": args.resolution,
        "input_ovoxels": len(coords),
        "latent_tokens": len(z.feats),
        "latent_channels": z.feats.shape[-1],
        "reconstruction_vertices": len(mesh.vertices),
        "reconstruction_faces": len(mesh.faces),
        "read_seconds": read_seconds,
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "output_ply_bytes": mesh_path.stat().st_size,
        "latent_npz_bytes": latent_path.stat().st_size,
        "method": "Official shape SC-VAE encoder and decoder on direct mesh-to-O-Voxel input; no texture or image model",
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print("RESULT", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
