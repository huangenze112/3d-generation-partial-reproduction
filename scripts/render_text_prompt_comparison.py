"""Same-camera qualitative comparison of two text-conditioned assets."""
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

from pathlib import Path
import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw

root = Path('/home/ubuntu/repro')
assets = [
    ('TRELLIS-text-xlarge', root / 'trellis_text_teapot_baseline/trellis_text_teapot.glb'),
    ('AR3D-R1 one-step', root / '3DGen-R1/repro_ar3d_teapot.glb'),
]
views = [('front-quarter', [1.2, .6, 1.2]),
         ('rear-quarter', [-1.2, .6, -1.2])]
canvas = Image.new('RGB', (1000, 1060), 'white')
draw = ImageDraw.Draw(canvas)
renderer = pyrender.OffscreenRenderer(500, 500)

def camera_pose(eye):
    eye = np.asarray(eye, dtype=float)
    z = eye / np.linalg.norm(eye)
    x = np.cross(np.array([0., 1., 0.]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((x, y, z))
    matrix[:3, 3] = eye
    return matrix

for column, (label, path) in enumerate(assets):
    asset = trimesh.load(path, force='scene', process=False)
    bounds = asset.bounding_box.bounds
    asset.apply_translation(-(bounds[0] + bounds[1]) / 2)
    asset.apply_scale(.99999 / (bounds[1] - bounds[0]).max())
    mesh = asset.to_mesh()
    scene = pyrender.Scene(bg_color=[255, 255, 255, 255],
                           ambient_light=[.65, .65, .65])
    scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False))
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.2)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.)
    for row, (view_label, eye) in enumerate(views):
        pose = camera_pose(eye)
        cam_node = scene.add(camera, pose=pose)
        light_node = scene.add(light, pose=pose)
        color, _ = renderer.render(scene)
        scene.remove_node(cam_node)
        scene.remove_node(light_node)
        x, y = column * 500, row * 530
        canvas.paste(Image.fromarray(color).convert('RGB'), (x, y + 30))
        draw.text((x + 10, y + 8), label + ' / ' + view_label, fill='black')
renderer.delete()
dest = root / 'three_paper_additional_results/text_prompt_comparison.png'
canvas.save(dest)
print('RENDER_OK', dest, flush=True)
