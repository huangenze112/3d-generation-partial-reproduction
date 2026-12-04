"""Build concise figures, tables, and hashes from two verified AR3D-R1 runs."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
RAW = HERE / "ar3d_evidence_20261203"
REF = HERE / "author_reference/09566ece30a78b841ff9750abe8652b1841db0cfecc092da1f540bde33989532"
FONT = "C:/Windows/Fonts/arial.ttf"
BOLD = "C:/Windows/Fonts/arialbd.ttf"


def load(seed):
    base = RAW / f"rose_seed{seed}"
    return base, *[json.loads((base / f).read_text(encoding="utf-8")) for f in
                   ("tokens_stats.json", "vq_stats.json", "surface_stats.json")]


def fit_content(path, target=420):
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image)
    mask = (arr.max(axis=2) > 15)
    ys, xs = np.where(mask)
    if len(xs):
        x0, x1 = max(0, xs.min() - 15), min(image.width, xs.max() + 16)
        y0, y1 = max(0, ys.min() - 15), min(image.height, ys.max() + 16)
        image = image.crop((x0, y0, x1, y1))
    image.thumbnail((target, target), Image.Resampling.LANCZOS)
    frame = Image.new("RGB", (460, 460), "black")
    frame.paste(image, ((460 - image.width) // 2, (460 - image.height) // 2))
    return frame


def comparison():
    labels = ("Author repository reference", "Our run: seed 42", "Our run: seed 43")
    images = (
        REF / "012.png",
        RAW / "rose_seed42/render/front.png",
        RAW / "rose_seed43/render/front.png",
    )
    canvas = Image.new("RGB", (1470, 660), "white")
    d = ImageDraw.Draw(canvas)
    bold, normal = ImageFont.truetype(BOLD, 25), ImageFont.truetype(FONT, 18)
    d.text((25, 18), "AR3D-R1: author's rose example and two reproduced outputs", fill=(30, 35, 42), font=bold)
    d.text((25, 55), "Prompt: A deep red rose ... a long, slender green stem ... without leaves or thorns.", fill=(70, 76, 85), font=normal)
    for i, (label, path) in enumerate(zip(labels, images)):
        x = 25 + i * 485
        d.text((x, 96), label, fill=(30, 35, 42), font=bold)
        canvas.paste(fit_content(path), (x, 135))
    d.text((25, 605), "Reference uses a repository image; generated views use one fixed camera. Each object is cropped independently.", fill=(70, 76, 85), font=normal)
    d.text((25, 631), "Both generated roses visibly have leaves, despite the prompt's 'without leaves' instruction.", fill=(150, 55, 45), font=normal)
    canvas.save(HERE / "rose_author_vs_generated.png")


def occupancy(arr):
    xyz = arr[:, 1:4].astype(int)
    hist = np.zeros((64, 64), np.uint8)
    x, z = np.clip(xyz[:, 0], 0, 63), np.clip(xyz[:, 2], 0, 63)
    np.add.at(hist, (63 - z, x), 1)
    strength = np.clip(np.log1p(hist) / np.log(8), 0, 1)
    color = np.zeros((64, 64, 3), np.uint8)
    color[..., 0] = (strength * 245).astype(np.uint8)
    color[..., 1] = (strength * 177).astype(np.uint8)
    color[..., 2] = (strength * 80).astype(np.uint8)
    return Image.fromarray(color).resize((320, 320), Image.Resampling.NEAREST)


def chain():
    canvas = Image.new("RGB", (1500, 1000), (248, 249, 251))
    d = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(BOLD, 28)
    heading = ImageFont.truetype(BOLD, 20)
    body = ImageFont.truetype(FONT, 17)
    mono = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 15)
    d.text((25, 18), "AR3D-R1 author example: verifiable inference chain", fill=(25, 30, 37), font=title)
    d.text((25, 58), "Official CSV prompt -> 1,024 mesh tokens -> VQ sparse coordinates -> conditioned surface -> textured GLB", fill=(75, 81, 88), font=body)
    col_x = (25, 395, 765, 1135)
    headers = ("1. Author prompt", "2. Mesh tokens", "3. Sparse structure", "4. Final GLB")
    for x, h in zip(col_x, headers):
        d.rounded_rectangle((x, 98, x + 340, 960), radius=12, fill="white", outline=(216, 222, 231), width=2)
        d.text((x + 15, 115), h, fill=(35, 42, 52), font=heading)
    prompt = load(42)[1]["description"]
    import textwrap
    for n, line in enumerate(textwrap.wrap(prompt, width=28)):
        d.text((col_x[0] + 15, 170 + n * 27), line, fill=(50, 55, 64), font=body)
    d.text((col_x[0] + 15, 390), "Source: example/example.csv", fill=(90, 96, 106), font=body)
    d.text((col_x[0] + 15, 425), "Reference asset: mesh.ply", fill=(90, 96, 106), font=body)
    canvas.paste(fit_content(REF / "012.png", target=300).resize((300, 300)), (col_x[0] + 20, 570))
    for row, seed in enumerate((42, 43)):
        base, tokens, vq, surface = load(seed)
        top = 170 + row * 390
        ids = json.loads((base / "mesh_tokens.json").read_text())
        d.text((col_x[1] + 15, top), f"seed {seed}: {tokens['mesh_token_count']} tokens", fill=(45, 50, 59), font=heading)
        d.text((col_x[1] + 15, top + 35), f"{tokens['unique_mesh_token_ids']} unique IDs", fill=(90, 96, 106), font=body)
        for n, line in enumerate(textwrap.wrap(" ".join(map(str, ids[:36])), width=30)):
            d.text((col_x[1] + 15, top + 73 + n * 21), line, fill=(65, 74, 85), font=mono)
        d.text((col_x[2] + 15, top), f"seed {seed}: {vq['unique_sparse_coords']} coords", fill=(45, 50, 59), font=heading)
        canvas.paste(occupancy(np.load(base / "sparse_coords.npy", allow_pickle=False)), (col_x[2] + 10, top + 35))
        d.text((col_x[3] + 15, top), f"seed {seed}: {surface['exported_faces']} faces", fill=(45, 50, 59), font=heading)
        frame = fit_content(base / "render/front.png", target=300).resize((300, 300))
        canvas.paste(frame, (col_x[3] + 10, top + 35))
    canvas.save(HERE / "ar3d_inference_chain.png")


def tables_and_manifest():
    rows = []
    for seed in (42, 43):
        base, tok, vq, surface = load(seed)
        rows.append({
            "author_example_id": tok["author_example_id"], "seed": seed,
            "mesh_tokens": tok["mesh_token_count"], "unique_token_ids": tok["unique_mesh_token_ids"],
            "sparse_coords": vq["unique_sparse_coords"],
            "raw_mesh_vertices": surface["raw_surface_vertices"], "raw_mesh_faces": surface["raw_surface_faces"],
            "GLB_vertices": surface["exported_vertices"], "GLB_faces": surface["exported_faces"],
            "token_generation_seconds": tok["token_generation_seconds"], "VQ_decode_seconds": vq["decode_seconds"],
            "surface_generation_seconds": surface["surface_generation_seconds"],
            "GLB_export_seconds": surface["GLB_export_seconds"],
            "GLB_sha256": surface["GLB_sha256"],
        })
    with (HERE / "two_seed_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    manifest = {}
    for path in [HERE / "remote_ar3d_rose_evidence.py", HERE / "remote_render_rose_evidence.py", RAW / "author_example.csv", REF / "mesh.ply", REF / "012.png", HERE / "ar3d_evidence_20261203.tar.gz"] + [
        RAW / f"rose_seed{s}" / name for s in (42, 43) for name in
        ("raw_response.txt", "mesh_tokens.json", "sparse_coords.npy", "surface_before_export.ply", "generated_rose.glb")
    ]:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[str(path.relative_to(HERE))] = {"bytes": path.stat().st_size, "sha256": h}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    comparison()
    chain()
    tables_and_manifest()
    print("Wrote rose_author_vs_generated.png, ar3d_inference_chain.png, two_seed_summary.csv, manifest.json")
