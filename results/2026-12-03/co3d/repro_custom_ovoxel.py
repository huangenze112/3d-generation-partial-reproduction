"""Official O-Voxel conversion on a custom generated teapot; not model inference."""
import argparse
import json
from pathlib import Path

import numpy as np
import o_voxel
import torch
import trimesh
from scipy.spatial import cKDTree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resolution", type=int, choices=(256, 512), required=True)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = args.resolution
    asset = trimesh.load(args.input, force="scene", process=False)
    bounds = asset.bounding_box.bounds
    center = (bounds[0] + bounds[1]) / 2
    scale = 0.99999 / (bounds[1] - bounds[0]).max()
    asset.apply_translation(-center)
    asset.apply_scale(scale)
    mesh = asset.to_mesh()
    print("INPUT_VERTICES_FACES", len(mesh.vertices), len(mesh.faces), flush=True)

    coords, dual, crossed = o_voxel.convert.mesh_to_flexible_dual_grid(
        torch.from_numpy(mesh.vertices).float(), torch.from_numpy(mesh.faces).long(),
        grid_size=res, aabb=[[-.5, -.5, -.5], [.5, .5, .5]],
        face_weight=1.0, boundary_weight=0.2, regularization_weight=1e-2, timing=True)
    mapping = torch.argsort(o_voxel.serialize.encode_seq(coords))
    coords, dual, crossed = coords[mapping], dual[mapping], crossed[mapping]
    print("VOXELS", len(coords), flush=True)
    mat_coords, attr = o_voxel.convert.textured_mesh_to_volumetric_attr(
        asset, grid_size=res, aabb=[[-.5, -.5, -.5], [.5, .5, .5]], timing=True)
    mat_mapping = torch.argsort(o_voxel.serialize.encode_seq(mat_coords))
    attr = {k: v[mat_mapping] for k, v in attr.items()}
    assert torch.equal(coords, mat_coords[mat_mapping]), "geometry/material coordinates differ"
    dual = (torch.clamp(dual * res - coords, 0, 1) * 255).to(torch.uint8)
    crossed = (crossed[:, 0:1] + 2 * crossed[:, 1:2] + 4 * crossed[:, 2:3]).to(torch.uint8)
    attr.update(dual_vertices=dual, intersected=crossed)
    vxz = out / f"teapot_{res}.vxz"
    o_voxel.io.write(str(vxz), coords, attr)
    saved_coords, saved = o_voxel.io.read(str(vxz))
    unpacked = torch.cat([(saved["intersected"] >> i) % 2 for i in range(3)], dim=-1).bool()
    rec_verts, rec_faces = o_voxel.convert.flexible_dual_grid_to_mesh(
        saved_coords.cuda(), (saved["dual_vertices"] / 255).cuda(),
        unpacked.cuda(), split_weight=None, grid_size=res,
        aabb=[[-.5, -.5, -.5], [.5, .5, .5]])
    rec = trimesh.Trimesh(vertices=rec_verts.cpu().numpy(),
                          faces=rec_faces.cpu().numpy(), process=False)
    ply = out / f"teapot_{res}.ply"
    rec.export(ply)
    np.random.seed(42)
    original_points = mesh.sample(100000)
    np.random.seed(100 + res)
    rec_points = rec.sample(100000)
    forward = cKDTree(rec_points).query(original_points, k=1)[0]
    backward = cKDTree(original_points).query(rec_points, k=1)[0]
    stats = dict(input_glb=args.input, resolution=res,
                 original_vertices=len(mesh.vertices), original_faces=len(mesh.faces),
                 voxels=len(coords), reconstructed_vertices=len(rec.vertices),
                 reconstructed_faces=len(rec.faces), vxz_bytes=vxz.stat().st_size,
                 ply_bytes=ply.stat().st_size, normalization="centered, longest side 0.99999",
                 sampling="100000 points each, numpy seeds 42 and 100+resolution",
                 surface_distance_l1_sum=float(forward.mean() + backward.mean()),
                 original_to_rec=float(forward.mean()), rec_to_original=float(backward.mean()),
                 p95_original_to_rec=float(np.quantile(forward, .95)),
                 p95_rec_to_original=float(np.quantile(backward, .95)))
    (out / f"teapot_{res}_metrics.json").write_text(json.dumps(stats, indent=2))
    print("RESULT", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
