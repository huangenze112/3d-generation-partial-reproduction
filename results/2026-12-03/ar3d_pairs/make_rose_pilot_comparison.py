"""Combine existing fixed-camera rose renders without altering their content."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE / "baseline_rose_seed42_montage.png"
RL = ROOT / "output" / "AR3D_R1_证据链_2026-12-03" / "ar3d_evidence_20261203" / "rose_seed42" / "render" / "montage.png"
images = [Image.open(BASE).convert("RGB"), Image.open(RL).convert("RGB")]
assert images[0].size == images[1].size == (1024, 1090)
sheet = Image.new("RGB", (2048, 1160), "white")
draw = ImageDraw.Draw(sheet)
draw.text((12, 12), "ShapeLLM-Omni base | seed 42", fill="black")
draw.text((1036, 12), "Published AR3D-R1 one-step | seed 42", fill="black")
draw.text((12, 36), "Prompt: deep red rose, green stem, without leaves or thorns", fill="black")
for col, item in enumerate(images):
    sheet.paste(item, (col * 1024, 70))
out = HERE / "rose_base_vs_rl_seed42.png"
sheet.save(out)
record = {
    "base_render_sha256": hashlib.sha256(BASE.read_bytes()).hexdigest(),
    "rl_render_sha256": hashlib.sha256(RL.read_bytes()).hexdigest(),
    "comparison_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    "prompt_key": "rose",
    "seed": 42,
    "camera_note": "Both meshes independently normalized; same four-view camera rig; not 3D registered.",
    "observation": "Leaves visible in both outputs although prompt forbids leaves.",
    "scope_note": "One matched prompt and seed is not a model-level performance estimate or RL causal test.",
}
(HERE / "rose_pilot_comparison.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(out)
