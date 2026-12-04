"""Validate the saved raw response -> tokens -> coordinates -> GLB chain."""
import ast
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
RAW = HERE / "ar3d_evidence_20261203"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


with (RAW / "author_example.csv").open(newline="", encoding="utf-8") as f:
    row = next(csv.DictReader(f))
prompt = ast.literal_eval(row["prompt"])[0]
results = {}
for seed in (42, 43):
    path = RAW / f"rose_seed{seed}"
    tokens_stats = json.loads((path / "tokens_stats.json").read_text())
    vq_stats = json.loads((path / "vq_stats.json").read_text())
    surface_stats = json.loads((path / "surface_stats.json").read_text())
    raw = (path / "raw_response.txt").read_text()
    extracted = [int(x) for x in re.findall(r"<mesh(\d+)>", raw)]
    saved = json.loads((path / "mesh_tokens.json").read_text())
    coords = np.load(path / "sparse_coords.npy", allow_pickle=False)
    glb_path = path / "generated_rose.glb"
    mesh = trimesh.load(glb_path, force="mesh", process=False)
    checks = {
        "prompt_matches_author_csv": tokens_stats["description"] == prompt,
        "author_id_matches_csv": tokens_stats["author_example_id"] == row["sha256"],
        "raw_response_sha256_matches": digest(path / "raw_response.txt") == tokens_stats["raw_response_sha256"],
        "raw_tokens_match_saved_json": extracted == saved,
        "all_1024_tokens_valid": len(saved) == 1024 and all(0 <= x < 8192 for x in saved),
        "coordinates_match_stats": list(coords.shape) == vq_stats["sparse_coord_shape"] and len(np.unique(coords, axis=0)) == vq_stats["unique_sparse_coords"],
        "coordinates_sha256_matches": digest(path / "sparse_coords.npy") == vq_stats["sparse_coords_sha256"],
        "GLB_sha256_matches": digest(glb_path) == surface_stats["GLB_sha256"],
        "GLB_faces_match_stats": len(mesh.faces) == surface_stats["exported_faces"],
        "GLB_has_texture": mesh.visual.kind == "texture",
    }
    results[str(seed)] = checks
    if not all(checks.values()):
        raise AssertionError(f"Seed {seed} failed: {[k for k, v in checks.items() if not v]}")
(HERE / "validation.json").write_text(json.dumps({"passed": True, "checks": results}, indent=2), encoding="utf-8")
print("VALIDATION_OK", sum(len(x) for x in results.values()), "checks")
