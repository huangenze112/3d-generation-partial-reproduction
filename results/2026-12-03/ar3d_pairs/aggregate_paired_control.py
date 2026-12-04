"""Validate and summarize paired checkpoint outputs after downloading them."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
PAIRED = HERE / "paired"
PROMPTS = ("rose", "teapot", "lantern", "cart")
SEEDS = (42, 43)
ATTRIBUTES = {
    "rose": ("red petals", "green stem", "no leaves", "no thorns"),
    "teapot": ("turquoise body", "curved spout", "C-shaped handle", "orange lid"),
    "lantern": ("brass body", "four glass panels", "top ring", "square base"),
    "cart": ("wooden body", "four black wheels", "open cargo bed", "long front handle"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def montage(left: Path, right: Path, out: Path, labels: tuple[str, str], prompt: str, seed: int) -> None:
    a, b = Image.open(left).convert("RGB"), Image.open(right).convert("RGB")
    if a.size != b.size:
        raise ValueError(f"size mismatch: {left} vs {right}")
    width, height = a.size
    sheet = Image.new("RGB", (width * 2, height + 70), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), f"{prompt} | seed {seed}", fill="black")
    draw.text((12, 34), labels[0], fill="black")
    draw.text((width + 12, 34), labels[1], fill="black")
    sheet.paste(a, (0, 70))
    sheet.paste(b, (width, 70))
    sheet.save(out)


def plain_views(render_dir: Path) -> Image.Image:
    """Build a source-neutral montage from unlabeled raw renders."""
    views = ("front", "side", "back", "quarter")
    canvas = Image.new("RGB", (1024, 1076), "white")
    draw = ImageDraw.Draw(canvas)
    for index, view in enumerate(views):
        frame = Image.open(render_dir / f"{view}.png").convert("RGB")
        x, y = (index % 2) * 512, (index // 2) * 538
        draw.text((x + 12, y + 6), view, fill="black")
        canvas.paste(frame, (x, y + 26))
    return canvas


def blind_montage(left: Path, right: Path, out: Path, prompt: str, seed: int) -> None:
    a, b = plain_views(left), plain_views(right)
    canvas = Image.new("RGB", (2048, 1146), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), f"{prompt} | seed {seed}", fill="black")
    draw.text((12, 34), "Candidate A", fill="black")
    draw.text((1036, 34), "Candidate B", fill="black")
    canvas.paste(a, (0, 70))
    canvas.paste(b, (1024, 70))
    canvas.save(out)


def main() -> None:
    if not PAIRED.exists():
        raise FileNotFoundError(PAIRED)
    (HERE / "comparison_figures").mkdir(exist_ok=True)
    (HERE / "blind_figures").mkdir(exist_ok=True)
    rng = random.Random(20261203)
    rows = []
    blind_map = []
    label_rows = []
    checks = []
    for prompt in PROMPTS:
        for seed in SEEDS:
            cases = {model: PAIRED / model / prompt / f"seed_{seed}" for model in ("base", "rl")}
            values = {}
            for model, folder in cases.items():
                tokens = read_json(folder / "mesh_tokens.json")
                token_stats = read_json(folder / "tokens_stats.json")
                vq_stats = read_json(folder / "vq_stats.json")
                surface_stats = read_json(folder / "surface_stats.json")
                glb = folder / "asset.glb"
                valid = (len(tokens) == 1024 and all(0 <= n < 8192 for n in tokens)
                         and surface_stats["glb_sha256"] == sha256(glb)
                         and token_stats["raw_response_sha256"] == sha256(folder / "raw_response.txt")
                         and vq_stats["coords_sha256"] == sha256(folder / "sparse_coords.npy"))
                checks.append({"prompt": prompt, "seed": seed, "model": model, "valid": valid})
                if not valid:
                    raise ValueError(f"integrity check failed: {folder}")
                values[model] = (tokens, token_stats, vq_stats, surface_stats)
            matching = sum(x == y for x, y in zip(values["base"][0], values["rl"][0]))
            row = {"prompt": prompt, "seed": seed, "token_positions_same": matching,
                   "token_positions_different": 1024 - matching}
            for model in ("base", "rl"):
                _, token_stats, vq_stats, surface_stats = values[model]
                row[f"{model}_generation_seconds"] = token_stats["generation_seconds"]
                row[f"{model}_sparse_coords"] = vq_stats["sparse_coord_shape"][0]
                row[f"{model}_glb_bytes"] = surface_stats["glb_bytes"]
                row[f"{model}_snapshot"] = token_stats["model_snapshot"]
            rows.append(row)
            images = {model: cases[model] / "render" / "montage.png" for model in ("base", "rl")}
            montage(images["base"], images["rl"], HERE / "comparison_figures" / f"{prompt}_seed{seed}.png",
                    ("ShapeLLM-Omni base", "Published AR3D-R1 one-step"), prompt, seed)
            order = ["base", "rl"]
            rng.shuffle(order)
            blind_id = f"{prompt}_seed{seed}"
            blind_montage(cases[order[0]] / "render", cases[order[1]] / "render",
                          HERE / "blind_figures" / f"{blind_id}.png", prompt, seed)
            blind_map.append({"case": blind_id, "A": order[0], "B": order[1]})
            for candidate in ("A", "B"):
                for attribute in ATTRIBUTES[prompt]:
                    label_rows.append({"case": blind_id, "candidate": candidate, "attribute": attribute,
                                       "score_1_yes_0_no_question_uncertain": "", "evidence_view": ""})
    fields = list(rows[0])
    with (HERE / "paired_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "blind_attribute_labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(label_rows[0]))
        writer.writeheader()
        writer.writerows(label_rows)
    (HERE / "blind_key.json").write_text(json.dumps(blind_map, indent=2), encoding="utf-8")
    (HERE / "integrity_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps({"paired_cases": len(rows), "model_outputs_checked": len(checks),
                      "all_integrity_checks_pass": all(item["valid"] for item in checks)}, indent=2))


if __name__ == "__main__":
    main()
