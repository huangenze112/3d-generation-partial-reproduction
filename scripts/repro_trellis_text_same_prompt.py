"""TRELLIS text-only baseline for the exact prompt used by AR3D-R1."""
import json
import os
import time
from pathlib import Path

os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'

import torch
from huggingface_hub import snapshot_download
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import postprocessing_utils

root = Path('/home/ubuntu/repro')
out = root / 'trellis_text_teapot_baseline'
out.mkdir(exist_ok=True)
prompt = 'Please generate a 3D mesh based on the prompt I provided: A turquoise ceramic teapot with a curved spout, a C-shaped handle, and an orange lid.'
seed = 42

# The cached public image and text components are assembled into a local
# pipeline.json, as in the prior AR3D-R1 experiment; no new weights are trained.
config = json.loads((root / '3DGen-R1/ar3d_trellis_local/pipeline.json').read_text())
text_root = Path(snapshot_download('microsoft/TRELLIS-text-xlarge', local_files_only=True))
for key in ('sparse_structure_flow_model', 'slat_flow_model'):
    config['args']['models'][key] = str(text_root / config['args']['models'][key])
config_dir = out / 'local_pipeline'
config_dir.mkdir(exist_ok=True)
(config_dir / 'pipeline.json').write_text(json.dumps(config))

start = time.perf_counter()
pipeline = TrellisTextTo3DPipeline.from_pretrained(str(config_dir))
pipeline.cuda()
load_seconds = time.perf_counter() - start
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
start = time.perf_counter()
with torch.no_grad():
    outputs = pipeline.run(prompt, seed=seed,
                           sparse_structure_sampler_params={'steps': 25},
                           slat_sampler_params={'steps': 25})
torch.cuda.synchronize()
infer_seconds = time.perf_counter() - start
peak_gib = torch.cuda.max_memory_allocated() / 1024**3
start = time.perf_counter()
glb = postprocessing_utils.to_glb(outputs['gaussian'][0], outputs['mesh'][0],
                                  simplify=.95, texture_size=1024)
dest = out / 'trellis_text_teapot.glb'
glb.export(str(dest))
export_seconds = time.perf_counter() - start
stats = {'model': 'microsoft/TRELLIS-text-xlarge', 'prompt': prompt,
         'seed': seed, 'steps_sparse_structure': 25, 'steps_slat': 25,
         'model_load_seconds': round(load_seconds, 2),
         'inference_seconds': round(infer_seconds, 2),
         'peak_allocated_gib': round(peak_gib, 2),
         'glb_export_seconds': round(export_seconds, 2),
         'glb_bytes': dest.stat().st_size}
(out / 'stats.json').write_text(json.dumps(stats, indent=2))
print('RESULT', json.dumps(stats), flush=True)
