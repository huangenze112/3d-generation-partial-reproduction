"""Compute O-Voxel paper Eq. (10) MD and Eq. (12-13) mesh F-score.

The geometry metric follows the published formula and 1M surface samples per
mesh, but the test object here is our own TRELLIS-generated teapot rather than
the paper's Toys4K-PBR or Sketchfab Featured benchmark.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh


def load_mesh(path: Path, normalize: bool) -> trimesh.Trimesh:
    scene = trimesh.load(path, force="scene", process=False)
    if normalize:
        bounds = scene.bounding_box.bounds
        scene.apply_translation(-(bounds[0] + bounds[1]) / 2)
        scene.apply_scale(0.99999 / (bounds[1] - bounds[0]).max())
    mesh = scene.to_mesh()
    if not len(mesh.faces):
        raise ValueError(f"Mesh has no faces: {path}")
    return mesh


def make_scene(mesh: trimesh.Trimesh) -> o3d.t.geometry.RaycastingScene:
    tensor = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.int32)),
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor)
    return scene


def query_squared(scene, points, chunk_size=100000):
    result = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), chunk_size):
        dist = scene.compute_distance(
            o3d.core.Tensor(points[start:start + chunk_size])
        ).numpy()
        result[start:start + len(dist)] = np.square(dist.astype(np.float64))
    return result


def compare(reference, prediction, seed, samples, threshold):
    t0 = time.perf_counter()
    np.random.seed(seed)
    ref_points = reference.sample(samples).astype(np.float32)
    np.random.seed(seed + 1)
    pred_points = prediction.sample(samples).astype(np.float32)
    pred_scene, ref_scene = make_scene(prediction), make_scene(reference)
    ref_to_pred = query_squared(pred_scene, ref_points)
    pred_to_ref = query_squared(ref_scene, pred_points)
    recall = float(np.mean(ref_to_pred < threshold))
    precision = float(np.mean(pred_to_ref < threshold))
    fscore = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "md": float((ref_to_pred.mean() + pred_to_ref.mean()) / 2),
        "md_times_1e6": float((ref_to_pred.mean() + pred_to_ref.mean()) / 2 * 1e6),
        "reference_to_prediction_mean_squared": float(ref_to_pred.mean()),
        "prediction_to_reference_mean_squared": float(pred_to_ref.mean()),
        "precision": precision,
        "recall": recall,
        "fscore": fscore,
        "seconds": time.perf_counter() - t0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()

    reference = load_mesh(args.reference, normalize=True)
    out = {
        "reference": str(args.reference),
        "reference_vertices": len(reference.vertices),
        "reference_faces": len(reference.faces),
        "reference_normalization": "centered, longest side 0.99999; prediction meshes retain the coordinate frame from this same conversion",
        "samples_per_mesh": args.samples,
        "squared_distance_threshold": 1e-8,
        "seed": args.seed,
        "metric": "paper Eq. 10 MD, Eq. 12-13 mesh F-score",
        "predictions": {},
    }
    for index, path in enumerate(args.prediction):
        prediction = load_mesh(path, normalize=False)
        score = compare(reference, prediction, args.seed + index * 10,
                        args.samples, threshold=1e-8)
        score.update(vertices=len(prediction.vertices), faces=len(prediction.faces))
        out["predictions"][str(path)] = score
        print("PAPER_METRIC", path.name, json.dumps(score), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print("OUTPUT", args.output, flush=True)


if __name__ == "__main__":
    main()
