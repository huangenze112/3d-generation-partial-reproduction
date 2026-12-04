"""Summarize the completed single-image, three-seed TRELLIS -> O-Voxel pilot."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

import six

# six 1.15's importer is not registered correctly under the local Python 3.14.
sys.modules.setdefault("six.moves", six.moves)
import matplotlib.pyplot as plt
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "output" / "三篇论文追加实验_2026-12-01" / "three_paper_additional_results" / "seed_geometry_metrics.json"
IMAGE = ROOT / "output" / "自选图片_TRELLIS_茶壶_2026-12-01" / "custom_teapot_input_1024.png"
data = json.loads(SOURCE.read_text(encoding="utf-8"))
seeds = [1, 2, 3]

rows = []
for seed in seeds:
    for resolution in (256, 512):
        item = data["ovoxel"][str(seed)][str(resolution)]
        rows.append(
            {
                "input_image": IMAGE.name,
                "trellis_seed": seed,
                "ovoxel_resolution": resolution,
                "surface_distance_sum": item["sum"],
                "active_voxels": item["voxels"],
                "vxz_bytes": item["vxz_bytes"],
            }
        )

with (OUT / "teapot_three_seed_direct_conversion.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

means = {
    resolution: statistics.mean(r["surface_distance_sum"] for r in rows if r["ovoxel_resolution"] == resolution)
    for resolution in (256, 512)
}
sizes = {
    resolution: statistics.mean(r["vxz_bytes"] for r in rows if r["ovoxel_resolution"] == resolution)
    for resolution in (256, 512)
}
pairwise = [x["sum"] for x in data["trellis_seed_pairwise_diversity"].values()]
summary = {
    "source_json": str(SOURCE.relative_to(ROOT)),
    "source_json_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    "input_image": str(IMAGE.relative_to(ROOT)),
    "input_image_sha256": hashlib.sha256(IMAGE.read_bytes()).hexdigest(),
    "n_independent_images": 1,
    "n_generated_meshes": 3,
    "mean_direct_conversion_distance": means,
    "mean_vxz_bytes": sizes,
    "mean_seed_pairwise_distance": statistics.mean(pairwise),
    "distance_ratio_256_over_512": means[256] / means[512],
    "storage_ratio_512_over_256": sizes[512] / sizes[256],
    "metric_note": data["metric"],
}
(OUT / "pilot_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
axes[0].imshow(Image.open(IMAGE))
axes[0].set_title("One synthetic input image")
axes[0].axis("off")

positions = range(len(seeds))
width = 0.32
for offset, resolution, color in [(-width / 2, 256, "#F4B000"), (width / 2, 512, "#287AA5")]:
    vals = [data["ovoxel"][str(seed)][str(resolution)]["sum"] * 1e5 for seed in seeds]
    axes[1].bar([p + offset for p in positions], vals, width=width, color=color, label=f"{resolution}³")
axes[1].set_xticks(list(positions), [str(seed) for seed in seeds])
axes[1].set_xlabel("TRELLIS seed")
axes[1].set_ylabel("Two-way surface distance × 10⁵ ↓")
axes[1].set_title("O-Voxel direct conversion")
axes[1].legend(frameon=False)
axes[1].spines[["top", "right"]].set_visible(False)

axes[2].bar(["256³", "512³"], [sizes[256] / 1e6, sizes[512] / 1e6], color=["#F4B000", "#287AA5"])
axes[2].set_ylabel("Mean .vxz size (MB) ↓")
axes[2].set_title("Storage trade-off")
axes[2].spines[["top", "right"]].set_visible(False)
fig.suptitle("Single-image pilot: three correlated meshes, not three independent images", fontsize=11)
fig.savefig(OUT / "teapot_direct_conversion_pilot.png", dpi=180)
plt.close(fig)

print(json.dumps(summary, ensure_ascii=False, indent=2))
