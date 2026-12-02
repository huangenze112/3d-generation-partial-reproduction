"""Paired O-Voxel fidelity over 3 TRELLIS seed assets, plus seed diversity."""
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

root = Path('/home/ubuntu/repro')
out = root / 'three_paper_additional_results'
out.mkdir(exist_ok=True)

def load_normalized(path):
    scene = trimesh.load(path, force='scene', process=False)
    bounds = scene.bounding_box.bounds
    scene.apply_translation(-(bounds[0] + bounds[1]) / 2)
    scene.apply_scale(.99999 / (bounds[1] - bounds[0]).max())
    return scene.to_mesh()

def make_scene(mesh):
    tensor_mesh = o3d.t.geometry.TriangleMesh(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.int32)))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor_mesh)
    return scene

def distance(a, b, seed_a, seed_b, count=50000):
    np.random.seed(seed_a)
    a_points = a.sample(count).astype(np.float32)
    np.random.seed(seed_b)
    b_points = b.sample(count).astype(np.float32)
    scene_a, scene_b = make_scene(a), make_scene(b)
    d_ab = scene_b.compute_distance(o3d.core.Tensor(a_points)).numpy()
    d_ba = scene_a.compute_distance(o3d.core.Tensor(b_points)).numpy()
    return {'a_to_b': float(d_ab.mean()), 'b_to_a': float(d_ba.mean()),
            'sum': float(d_ab.mean() + d_ba.mean())}

results = {'normalization': 'center and scale longest side to 0.99999',
           'metric': '50k surface samples each; mean unsigned point-to-opposite-triangle-mesh distance in both directions, summed',
           'ovoxel': {}, 'trellis_seed_pairwise_diversity': {}}
originals = {}
for seed in (1, 2, 3):
    original = load_normalized(root / f'trellis_custom_teapot/seed_{seed}/sample.glb')
    originals[seed] = original
    results['ovoxel'][str(seed)] = {}
    for res in (256, 512):
        folder = (root / 'ovoxel_custom_teapot') if seed == 1 else (root / f'ovoxel_teapot_seed_{seed}')
        recovered = trimesh.load(folder / f'teapot_{res}.ply', force='mesh', process=False)
        metric = distance(original, recovered, 42 + seed, 100 + res)
        metric['voxels'] = json.loads((folder / f'teapot_{res}_metrics.json').read_text())['voxels']
        metric['vxz_bytes'] = (folder / f'teapot_{res}.vxz').stat().st_size
        results['ovoxel'][str(seed)][str(res)] = metric
        print('OVOXEL', seed, res, json.dumps(metric), flush=True)
for a, b in ((1, 2), (1, 3), (2, 3)):
    metric = distance(originals[a], originals[b], 1000 + a, 1000 + b)
    results['trellis_seed_pairwise_diversity'][f'{a}-{b}'] = metric
    print('TRELLIS_PAIR', a, b, json.dumps(metric), flush=True)
(out / 'seed_geometry_metrics.json').write_text(json.dumps(results, indent=2))
