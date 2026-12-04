"""Make a visual audit sheet, keeping held-out views distinct from renders."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


HERE = Path(__file__).resolve().parent
INPUTS = HERE / "co3d_inputs_v2_20261203"
OUTPUTS = HERE / "co3d_trellis_20261203"
FIELDS = ("source input", "generated front", "generated quarter", "held-out photo 1", "held-out photo 2")
SIZE = 250
GAP = 8


def fit(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.LANCZOS)


def main() -> None:
    manifest = json.loads((INPUTS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"]
    width = (SIZE + GAP) * len(FIELDS) + GAP
    row_height = SIZE + 42
    sheet = Image.new("RGB", (width, 58 + row_height * len(items)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, field in enumerate(FIELDS):
        draw.text((GAP + col * (SIZE + GAP), 8), field, fill="black")
    draw.text((GAP, 28), "CO3Dv2 source + TRELLIS seed 42; held-out photos are not camera aligned to renders", fill="#555555")
    for row, item in enumerate(items):
        item_id = item["item_id"]
        folder = INPUTS / item_id
        render = OUTPUTS / item_id / "seed_42" / "render"
        paths = [folder / "input_1024.png", render / "front.png", render / "quarter.png",
                 folder / "heldout_1.jpg", folder / "heldout_2.jpg"]
        top = 58 + row * row_height
        for col, path in enumerate(paths):
            x = GAP + col * (SIZE + GAP)
            if path.exists():
                image = fit(path)
                sheet.paste(image, (x + (SIZE - image.width) // 2, top))
            else:
                draw.text((x + 16, top + 100), "missing", fill="red")
        draw.text((GAP, top + SIZE + 4), item_id, fill="black")
    dest = HERE / "co3d_real_photo_evidence_sheet.png"
    sheet.save(dest)
    print(dest)


if __name__ == "__main__":
    main()
