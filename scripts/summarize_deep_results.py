"""Summarize downloaded raw metrics without changing their definitions."""
import csv
import json
from pathlib import Path

root = Path(__file__).parent / "deep_results_20261202"
rows = []
for obj in ("teapot", "lantern", "cart"):
    for res in (256, 512):
        folder = root / f"scvae_{obj}{'_512' if res == 512 else ''}_20261201"
        stats = json.loads((folder / "stats.json").read_text())
        raw = json.loads((folder / "paper_geometry_metrics.json").read_text())
        scores = raw["predictions"]
        direct = next((v for k, v in scores.items() if k.endswith(f"teapot_{res}.ply")), None)
        if direct is None and obj == "teapot" and res == 512:
            earlier = json.loads((root / "scvae_teapot_20261201" /
                                  "paper_geometry_metrics.json").read_text())
            direct = next(v for k, v in earlier["predictions"].items()
                          if k.endswith("teapot_512.ply"))
        if direct is None:
            raise ValueError(f"Missing direct O-Voxel metric for {obj} {res}")
        compressed = next(v for k, v in scores.items() if k.endswith("shape_scvae_reconstruction.ply"))
        rows.append({
            "object": obj,
            "resolution": res,
            "input_ovoxels": stats["input_ovoxels"],
            "shape_latent_tokens": stats["latent_tokens"],
            "direct_md_x1e6": direct["md_times_1e6"],
            "scvae_md_x1e6": compressed["md_times_1e6"],
            "direct_fscore": direct["fscore"],
            "scvae_fscore": compressed["fscore"],
            "scvae_encode_seconds": stats["encode_seconds"],
            "scvae_decode_seconds": stats["decode_seconds"],
            "scvae_peak_allocated_gib": stats["peak_allocated_gib"],
            "reference_glb": raw["reference"],
        })

with (root / "deep_results_summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
(root / "deep_results_summary.json").write_text(
    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

prompt_rows = []
for name in ("lantern", "cart"):
    t = json.loads((root / "shared_text_prompts_20261201" / "trellis" / f"{name}_stats.json").read_text())
    a_dir = root / "shared_text_prompts_20261201" / "ar3d"
    a_tokens = json.loads((a_dir / f"{name}_tokens_stats.json").read_text())
    a_surface = json.loads((a_dir / f"{name}_surface_stats.json").read_text())
    prompt_rows.append({"prompt": name, "text": t["prompt"],
                        "trellis_inference_seconds": t["inference_seconds"],
                        "trellis_export_seconds": t["glb_export_seconds"],
                        "trellis_glb_bytes": t["glb_bytes"],
                        "ar_mesh_tokens": a_tokens["mesh_tokens"],
                        "ar_token_seconds": a_tokens["generate_seconds"],
                        "ar_sparse_coords": a_surface["sparse_coords"],
                        "ar_surface_seconds": a_surface["surface_generation_seconds"],
                        "ar_export_seconds": a_surface["export_seconds"],
                        "ar_glb_bytes": a_surface["glb_bytes"]})
with (root / "text_prompt_stats.csv").open("w", newline="", encoding="utf-8-sig") as fh:
    writer = csv.DictWriter(fh, fieldnames=prompt_rows[0])
    writer.writeheader()
    writer.writerows(prompt_rows)

for row in rows:
    print(row["object"], row["resolution"], row["input_ovoxels"],
          row["shape_latent_tokens"],
          f"{row['direct_md_x1e6']:.6f}", f"{row['scvae_md_x1e6']:.6f}",
          f"{row['scvae_fscore']:.4f}")
for row in prompt_rows:
    print("PROMPT", row["prompt"], row["trellis_glb_bytes"],
          row["ar_mesh_tokens"], row["ar_sparse_coords"], row["ar_glb_bytes"])
