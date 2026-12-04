"""Render reference and generated rose meshes with a fixed four-view camera rig."""
import argparse
import json
import os
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "egl"

import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont


VIEWS = [
    ("front", [0, .12, 1.4]),
    ("side", [1.4, .12, 0]),
    ("back", [0, .12, -1.4]),
    ("quarter", [1.0, .22, 1.0]),
]


def pose(eye):
    eye = np.asarray(eye, dtype=float)
    z = eye / np.linalg.norm(eye)
    up = np.array([0., 1., 0.])
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([x, y, z])
    matrix[:3, 3] = eye
    return matrix


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--label", required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(args.input, force="mesh", process=False)
    original_bounds = mesh.bounds.copy()
    rotated_from_z_up = False
    # The repository's reference PLY is Z-up; exported GLBs are Y-up.
    if args.input.suffix.lower() == ".ply":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        rotated_from_z_up = True
    bounds = mesh.bounds
    center = bounds.mean(axis=0)
    scale = 1 / (bounds[1] - bounds[0]).max()
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)

    scene = pyrender.Scene(bg_color=[0, 0, 0, 1], ambient_light=[.75, .75, .75])
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
    camera = pyrender.OrthographicCamera(xmag=.68, ymag=.68)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
    renderer = pyrender.OffscreenRenderer(512, 512)
    canvas = Image.new("RGB", (1024, 1090), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, eye) in enumerate(VIEWS):
        camera_node = scene.add(camera, pose=pose(eye))
        light_node = scene.add(light, pose=pose(eye))
        color, _ = renderer.render(scene)
        scene.remove_node(camera_node)
        scene.remove_node(light_node)
        frame = Image.fromarray(color).convert("RGB")
        frame.save(args.output_dir / f"{name}.png")
        x, y = (index % 2) * 512, (index // 2) * 545
        canvas.paste(frame, (x, y + 30))
        draw.text((x + 12, y + 8), f"{args.label}: {name}", fill=(0, 0, 0))
    renderer.delete()
    canvas.save(args.output_dir / "montage.png")
    (args.output_dir / "render_metadata.json").write_text(json.dumps({
        "input": str(args.input), "label": args.label,
        "original_bounds": original_bounds.tolist(), "rotated_reference_z_up_to_y_up": rotated_from_z_up,
        "normalization_center_after_axis_rotation": center.tolist(), "normalization_scale": scale,
        "camera": "orthographic", "xmag": .68, "ymag": .68,
        "views": VIEWS, "canvas": [1024, 1090], "single_view": [512, 512],
        "purpose": "qualitative side-by-side; each mesh independently centered and scaled, no 3D registration",
    }, indent=2))
    print("RENDER_OK", args.label, args.output_dir / "montage.png", flush=True)


if __name__ == "__main__":
    main()
