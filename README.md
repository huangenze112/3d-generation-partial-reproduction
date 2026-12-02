# Three 3D-generation papers: partial reproduction and comparison

This repository accompanies a course review of **TRELLIS (CVPR 2025)**,
**O-Voxel / TRELLIS.2 (CVPR 2026)**, and **AR3D-R1 (CVPR 2026)**.
It contains our measured outputs, selected visualizations, runnable experiment
scripts, and Chinese/English reports. This is a **partial reproduction**, not a
replication of any paper's full benchmark or a new model release.

## What was run

| Work | Public author example | Additional experiment |
|---|---|---|
| TRELLIS | Repository `T.png` image-to-3D demo | Text inference and selected custom prompts |
| O-Voxel | `DamagedHelmet.glb` mesh/voxel/mesh conversion demo | Three generated assets at 256³ and 512³, direct conversion and shape SC-VAE |
| AR3D-R1 | Author demo car prompt, one-step inference | Three shared prompts compared descriptively with TRELLIS-text |

The six O-Voxel measurements are in [`results/metrics/deep_results_summary.csv`](results/metrics/deep_results_summary.csv).
For each trial, the corresponding JSON records the geometry metrics. Plots in
`results/figures` are rendered from our archived outputs. Four exported GLBs
for the lantern/cart shared prompts are in `results/models`.

**Interpretation boundary:** The three shape assets are our generated objects,
not the authors' Toys4K-PBR or Sketchfab evaluation sets. The paper's aggregate
metrics must not be ranked against our three single-object values. The text
comparisons use one seed and selected views; no no-RL control, RL ablation,
material SC-VAE evaluation, or complete benchmark was run. We did not design a
systematic negative experiment. Visible prompt omissions and the low 256³ cart
reconstruction F-score are observations from the limited runs.

## Repository layout

- `report/`: corrected Chinese and English Word reports, plus ACL-style LaTeX sources and figures.
- `results/metrics/`: original summary CSV and per-trial geometry JSON records.
- `results/figures/`: our visual comparisons and result plots.
- `results/models/`: four selected shared-prompt output GLBs.
- `scripts/`: our experiment and rendering scripts; these require the corresponding upstream repositories, checkpoints, and GPU environment.
- `FILE_MANIFEST.sha256`: checksums of included files.

Large intermediate PLY/VXZ meshes, model weights, entire paper PDFs, private
remote-machine details, and terminal sessions are intentionally outside this
Git repository. The locally archived full experiment data remain separate.
Images assembled from public author examples are labelled as **our local runs**,
not as figures extracted from the papers. Upstream code, assets, weights and
ACL template files retain their respective upstream terms.

## 中文说明

本仓库收录三篇论文的**部分复现**材料：六组 O-Voxel 几何指标及逐次 JSON、
三条共同提示词的可视化与部分 GLB、复现脚本，以及中英文综述。作者示例已运行，
但并未完成完整论文基准、材质分支或强化学习消融。三件资产不是原论文测试集，
因此不能用单物体指标与原文总体均值比较优劣。本次也没有设计系统性负面实验。

See the report for paper citations, exact protocol, limitations, and qualitative observations.
