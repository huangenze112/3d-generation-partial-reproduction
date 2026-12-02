"""Render two text-conditioned GLBs from the same cameras and framing."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trellis", type=Path, required=True)
    parser.add_argument("--ar3d", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assets = [("TRELLIS text", args.trellis), ("AR3D-R1 one-step", args.ar3d)]
    views = [("front quarter", [1.2, 0.6, 1.2]),
             ("rear quarter", [-1.2, 0.6, -1.2])]
    cell, label_h = 500, 30
    canvas = Image.new("RGB", (cell * 2, (cell + label_h) * 2), "white")
    draw = ImageDraw.Draw(canvas)
    renderer = pyrender.OffscreenRenderer(cell, cell)
    for col, (label, path) in enumerate(assets):
        asset = trimesh.load(path, force="scene", process=False)
        bounds = asset.bounding_box.bounds
        asset.apply_translation(-(bounds[0] + bounds[1]) / 2)
        asset.apply_scale(0.99999 / (bounds[1] - bounds[0]).max())
        mesh = asset.to_mesh()
        scene = pyrender.Scene(bg_color=[255, 255, 255, 255],
                               ambient_light=[0.65, 0.65, 0.65])
        scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.2)
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
        for row, (view_label, eye) in enumerate(views):
            pose = camera_pose(eye)
            cam_node = scene.add(camera, pose=pose)
            light_node = scene.add(light, pose=pose)
            color, _ = renderer.render(scene)
            scene.remove_node(cam_node)
            scene.remove_node(light_node)
            x, y = col * cell, row * (cell + label_h)
            canvas.paste(Image.fromarray(color).convert("RGB"), (x, y + label_h))
            draw.text((x + 10, y + 8), f"{label} / {view_label}", fill="black")
    renderer.delete()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print("RENDER_OK", args.output, flush=True)


if __name__ == "__main__":
    main()
