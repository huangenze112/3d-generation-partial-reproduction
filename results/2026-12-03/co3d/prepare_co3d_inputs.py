"""Choose reproducible CO3Dv2 source/held-out frames and prepare masked inputs.

The selected views support visual inspection. They are not camera-registered
ground truth for a generated TRELLIS mesh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageStat


CATEGORIES = ("bottle", "cup", "chair", "toybus", "plant")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def subject_score(mask_path: Path) -> float:
    with Image.open(mask_path) as image:
        mask = image.convert("L")
        mask.thumbnail((128, 128))
        binary = mask.point(lambda pixel: 255 if pixel >= 128 else 0)
        box = binary.getbbox()
        if box is None:
            return -1.0
        width, height = binary.size
        area = sum(pixel != 0 for pixel in binary.getdata()) / (width * height)
        if not 0.08 <= area <= 0.70:
            return -1.0
        left, top, right, bottom = box
        if left < 2 or top < 2 or right > width - 2 or bottom > height - 2:
            return -1.0
        cx = (left + right) / (2 * width)
        cy = (top + bottom) / (2 * height)
        return area - 0.20 * (abs(cx - 0.5) + abs(cy - 0.5))


def prepare_source(image_path: Path, mask_path: Path, target: Path) -> dict:
    with Image.open(image_path) as source, Image.open(mask_path) as mask_image:
        rgb = source.convert("RGB")
        alpha = mask_image.convert("L")
        if alpha.size != rgb.size:
            alpha = alpha.resize(rgb.size, Image.Resampling.BILINEAR)
        alpha = alpha.point(lambda pixel: 255 if pixel >= 128 else 0)
        box = alpha.getbbox()
        if box is None:
            raise ValueError(f"empty mask: {mask_path}")
        width, height = rgb.size
        margin = int(max(box[2] - box[0], box[3] - box[1]) * 0.13)
        left, top = max(0, box[0] - margin), max(0, box[1] - margin)
        right, bottom = min(width, box[2] + margin), min(height, box[3] + margin)
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)
        crop = rgba.crop((left, top, right, bottom))
        scale = min(900 / crop.width, 900 / crop.height)
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (1024, 1024), (255, 255, 255, 0))
        canvas.alpha_composite(crop, ((1024 - crop.width) // 2, (1024 - crop.height) // 2))
        canvas.save(target)
        return {"raw_size": [width, height], "crop_box": [left, top, right, bottom], "mask_bbox": list(box)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--links-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    links = json.loads(args.links_json.read_text(encoding="utf-8"))["singlesequence"]
    records = []
    thumbs = []
    for category in CATEGORIES:
        category_dir = args.dataset_root / category
        sequences = sorted(p for p in category_dir.iterdir() if (p / "images").is_dir())
        for sequence in sequences:
            frames = sorted(p for p in (sequence / "images").glob("*.jpg") if (sequence / "masks" / f"{p.stem}.png").exists())
            if len(frames) < 12:
                continue
            candidates = frames[len(frames) // 5 : 4 * len(frames) // 5 : max(1, len(frames) // 35)]
            scored = [(subject_score(sequence / "masks" / f"{p.stem}.png"), p) for p in candidates]
            best_score, source = max(scored, key=lambda item: item[0])
            if best_score < 0:
                continue
            source_index = frames.index(source)
            eligible_holdouts = []
            for index, frame in enumerate(frames):
                if min((index - source_index) % len(frames), (source_index - index) % len(frames)) < len(frames) // 8:
                    continue
                if subject_score(sequence / "masks" / f"{frame.stem}.png") < 0:
                    continue
                with Image.open(frame) as candidate:
                    if ImageStat.Stat(candidate.convert("L")).mean[0] < 20:
                        continue
                eligible_holdouts.append(index)
            if len(eligible_holdouts) < 2:
                continue
            holdout_indices = []
            for offset in (len(frames) // 3, 2 * len(frames) // 3):
                ideal = (source_index + offset) % len(frames)
                choices = [index for index in eligible_holdouts if index not in holdout_indices]
                holdout_indices.append(min(choices, key=lambda index: min((index - ideal) % len(frames), (ideal - index) % len(frames))))
            item_id = f"{category}_{sequence.name}"
            dest = args.output_dir / item_id
            dest.mkdir(parents=True, exist_ok=True)
            processed = dest / "input_1024.png"
            prep = prepare_source(source, sequence / "masks" / f"{source.stem}.png", processed)
            holdouts = []
            for index, holdout_index in enumerate(holdout_indices, 1):
                frame = frames[holdout_index]
                target = dest / f"heldout_{index}.jpg"
                target.write_bytes(frame.read_bytes())
                holdouts.append({"frame": str(frame.relative_to(args.dataset_root)), "sha256": sha256(target)})
            record = {
                "item_id": item_id, "category": category, "sequence": sequence.name,
                "dataset": "CO3Dv2 single-sequence subset", "dataset_repository": "https://github.com/facebookresearch/co3d",
                "source_archives": links[category], "license_file": str((category_dir / "LICENSE").relative_to(args.dataset_root)),
                "source_frame": str(source.relative_to(args.dataset_root)),
                "source_mask": str((sequence / "masks" / f"{source.stem}.png").relative_to(args.dataset_root)),
                "source_image_sha256": sha256(source), "source_mask_sha256": sha256(sequence / "masks" / f"{source.stem}.png"),
                "prepared_input_sha256": sha256(processed), "source_selection_score": best_score,
                "preprocessing": prep, "heldout_views": holdouts,
            }
            (dest / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            records.append(record)
            thumbs.append((item_id, processed, [dest / "heldout_1.jpg", dest / "heldout_2.jpg"]))

    manifest = {"selection_rule": "largest centered, unclipped mask among subsampled middle 60% of frames; held-outs are valid nonblack frames nearest temporal offsets n/3 and 2n/3", "items": records}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not thumbs:
        raise RuntimeError("No eligible source frames were found")
    sheet = Image.new("RGB", (3 * 320, len(thumbs) * 280), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (label, source, holdouts) in enumerate(thumbs):
        for col, path in enumerate([source, *holdouts]):
            with Image.open(path) as original:
                tile = original.convert("RGBA")
                tile.thumbnail((310, 245), Image.Resampling.LANCZOS)
                background = Image.new("RGBA", tile.size, "white")
                background.alpha_composite(tile)
                sheet.paste(background.convert("RGB"), (col * 320 + (320 - tile.width) // 2, row * 280 + 28))
            draw.text((col * 320 + 8, row * 280 + 8), f"{label}: {['input', 'heldout 1', 'heldout 2'][col]}", fill="black")
    sheet.save(args.output_dir / "co3d_selection_contact_sheet.jpg", quality=90)
    print(json.dumps({"selected_objects": len(records), "manifest": str(args.output_dir / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
