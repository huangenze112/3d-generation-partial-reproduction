from pathlib import Path
import csv
import shutil
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output' / '图像与结果对照_2026-12-03'
FIG = ROOT / 'acl_review_detailed_2026-12-02' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

def font(size, bold=False):
    name = 'arialbd.ttf' if bold else 'arial.ttf'
    return ImageFont.truetype(f'C:/Windows/Fonts/{name}', size)

def fit(im, box, fill='white'):
    return ImageOps.pad(im.convert('RGB'), box, method=Image.Resampling.LANCZOS, color=fill)

trellis = Image.open(ROOT/'output/复现实验结果_2026-12-01/trellis_result_preview.png')
helmet = Image.open(ROOT/'output/复现实验结果_2026-12-01/ovoxel_reconstruction_preview.png')
car = Image.open(ROOT/'output/复现实验深化_2026-12-01/3DGen-R1/ar3d_car_montage.png')

W,H=1800,640
canvas=Image.new('RGB',(W,H),'white')
d=ImageDraw.Draw(canvas)
d.text((30,19),'Executed author-repository examples: visual evidence',font=font(30,True),fill='#20262d')
d.text((30,57),'These are our saved outputs from public demo workflows; they are not images or benchmark scores from the papers.',font=font(18),fill='#59636e')
cards=[
 ('TRELLIS', 'repository T.png → image-to-3D', trellis.crop((30,78,788,430))),
 ('O-Voxel / TRELLIS.2', 'DamagedHelmet.glb → O-Voxel → mesh', helmet.crop((25,75,875,925))),
 ('AR3D-R1', 'demo car prompt → one-step inference', car.crop((0,25,1024,540))),
]
for i,(name,sub,im) in enumerate(cards):
    x=30+i*590
    d.rounded_rectangle((x,101,x+560,570),radius=12,outline='#cbd2d9',width=2,fill='#f9fafb')
    d.text((x+18,119),name,font=font(22,True),fill='#1d2935')
    d.text((x+18,151),sub,font=font(16),fill='#4b5968')
    panel=fit(im,(524,345),'#111111')
    canvas.paste(panel,(x+18,188))
    d.text((x+18,541),'Source: saved local run output',font=font(14),fill='#677481')
d.text((30,597),'Scope: inference / conversion demonstrations only. O-Voxel geometry metrics below use three other assets; RL ablation was not run.',font=font(16),fill='#343f49')
canvas.save(OUT/'author_demo_evidence.png')
shutil.copy2(OUT/'author_demo_evidence.png',FIG/'author_demo_evidence.png')

# Use the measured six rows only. The published paper averages have different
# datasets and preprocessing, so they are deliberately not plotted on this axis.
src=ROOT/'output/三篇论文追加实验_2026-12-01/deep_results_20261202/deep_results_summary.csv'
with src.open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
print('CSV columns:', list(rows[0]))
print('CSV rows:', len(rows))
import math
plot=Image.new('RGB',(1800,690),'white'); pd=ImageDraw.Draw(plot)
pd.text((900,25),'Our three generated assets: conversion and learned reconstruction error',font=font(29,True),fill='#20262d',anchor='mt')
pd.text((110,76),'Mesh Distance × 10⁶  |  logarithmic scale  |  lower is better',font=font(19),fill='#48535e')
top,bottom=152,535
def py(v):
    return int(bottom-(math.log10(v)-math.log10(5e-5))/(math.log10(.3)-math.log10(5e-5))*(bottom-top))
for tick in [1e-4,1e-3,1e-2,1e-1]:
    y=py(tick);pd.line((105,y,1740,y),fill='#d8dee3',width=2)
    pd.text((93,y),f'{tick:g}',font=font(17),fill='#4a535c',anchor='rm')
for j,obj in enumerate(['teapot','lantern','cart']):
    rr=[r for r in rows if r.get('object','').lower()==obj]
    rr=sorted(rr,key=lambda r:int(r['resolution']))
    cx=350+j*540
    pd.text((cx,109),obj.capitalize(),font=font(25,True),fill='#24313c',anchor='mt')
    for k,r in enumerate(rr):
        gc=cx-120+k*225
        vals=[float(r['direct_md_x1e6']),float(r['scvae_md_x1e6'])]
        for i,(val,color) in enumerate(zip(vals,['#2b8181','#d9795d'])):
            x=gc-42+i*46;y=py(val)
            pd.rectangle((x,y,x+35,bottom),fill=color)
            pd.text((x+17,y-5),f'{val:.3g}',font=font(15),fill='#20262d',anchor='ms')
        pd.text((gc,552),f"{r['resolution']}³",font=font(19),fill='#26333e',anchor='mt')
pd.rectangle((565,603,590,628),fill='#2b8181');pd.text((602,616),'Direct conversion',font=font(18),fill='#26333e',anchor='lm')
pd.rectangle((900,603,925,628),fill='#d9795d');pd.text((937,616),'Shape SC-VAE',font=font(18),fill='#26333e',anchor='lm')
pd.text((900,664),'Own measurements only. The papers use different objects and evaluation populations.',font=font(17),fill='#576470',anchor='mt')
plot.save(OUT/'ovoxel_own_results.png')
shutil.copy2(OUT/'ovoxel_own_results.png',FIG/'ovoxel_own_results.png')
