"""Render original, direct O-Voxel, and shape SC-VAE depth with one camera.

Depth visualization avoids the inconsistent face winding in these raw meshes.
It is qualitative evidence, not a paper benchmark or PBR comparison.
"""
import os
os.environ["PYOPENGL_PLATFORM"] = "egl"

import argparse
from pathlib import Path

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw


def camera_pose(eye):
    eye = np.asarray(eye, dtype=float)
    z = eye / np.linalg.norm(eye)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([x, y, z])
    pose[:3, 3] = eye
    return pose


def load_mesh(path, normalize):
    scene = trimesh.load(path, force="scene", process=False)
    if normalize:
        bounds = scene.bounding_box.bounds
        scene.apply_translation(-(bounds[0] + bounds[1]) / 2)
        scene.apply_scale(0.99999 / (bounds[1] - bounds[0]).max())
    return scene.to_mesh()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--scvae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = [("Original mesh", args.original, True),
               ("Direct O-Voxel", args.direct, False),
               ("SC-VAE decode", args.scvae, False)]
    views = [("front quarter", [1.2, 0.6, 1.2]),
             ("rear quarter", [-1.2, 0.6, -1.2])]
    cell, label_h = 480, 32
    canvas = Image.new("RGB", (cell * 3, (cell + label_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    renderer = pyrender.OffscreenRenderer(cell, cell)
    for col, (label, path, normalize) in enumerate(entries):
        mesh = load_mesh(path, normalize)
        scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.65] * 3)
        scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False,
                                            material=pyrender.MetallicRoughnessMaterial(
                                                baseColorFactor=[0.57, 0.68, 0.79, 1.0],
                                                metallicFactor=0.0, roughnessFactor=0.8,
                                                doubleSided=True)))
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3)
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
        for row, (view_label, eye) in enumerate(views):
            pose = camera_pose(eye)
            cam_node = scene.add(camera, pose=pose)
            light_node = scene.add(light, pose=pose)
            _, depth = renderer.render(scene)
            scene.remove_node(cam_node)
            scene.remove_node(light_node)
            top = row * (cell + label_h)
            gray = np.full(depth.shape, 255, dtype=np.uint8)
            valid = depth > 0
            gray[valid] = np.clip(50 + 160 * (depth[valid] - 1.2) / 1.2,
                                  0, 230).astype(np.uint8)
            canvas.paste(Image.fromarray(gray).convert("RGB"), (col * cell, top + label_h))
            draw.text((col * cell + 10, top + 8), f"{label} / {view_label} / depth", fill="black")
    renderer.delete()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print("RENDER_OK", args.output, flush=True)


if __name__ == "__main__":
    main()
