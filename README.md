# Three 3D-generation papers: partial reproduction and comparison

This repository accompanies a course review of **TRELLIS (CVPR 2025)**,
**O-Voxel / TRELLIS.2 (CVPR 2026)**, and **AR3D-R1 (CVPR 2026)**.
It contains our measured outputs, selected visualizations, runnable experiment
scripts, and Chinese/English reports. This is a **partial reproduction**, not a
replication of any paper's full benchmark or a new model release.

## Latest experiment update

The [2026-12-03 results](results/2026-12-03/) add six public CO3Dv2 objects, twelve TRELLIS image-to-3D outputs, matched O-Voxel conversion at two resolutions, six objects of shape SC-VAE reconstruction at both resolutions, and eight public base/AR3D-R1 checkpoint pairs (sixteen outputs). The linked directory contains source manifests, per-case metrics, generated assets, fixed-view images, integrity checks, and scripts. **No report files were added in this update.**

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

**Interpretation boundary for the early experiment:** The three shape assets are our generated objects,
not the authors' Toys4K-PBR or Sketchfab evaluation sets. The paper's aggregate
metrics must not be ranked against our three single-object values. The text
comparisons use one seed and selected views; no no-RL control, RL ablation,
material SC-VAE evaluation, or complete benchmark was run in that early round.
The later public-checkpoint pairs and CO3Dv2 experiments are documented in
[`results/2026-12-03/`](results/2026-12-03/). They still do not establish a
training-level RL effect or the papers' full benchmark rankings.

## Repository layout

- `report/`: corrected Chinese and English Word reports, plus ACL-style LaTeX sources and figures.
- `results/metrics/`: original summary CSV and per-trial geometry JSON records.
- `results/figures/`: our visual comparisons and result plots.
- `results/models/`: four selected shared-prompt output GLBs.
- `results/2026-12-03/`: later CO3Dv2 and AR3D-R1 experiments, with per-case evidence and selected outputs.
- `scripts/`: our experiment and rendering scripts; these require the corresponding upstream repositories, checkpoints, and GPU environment.
- `FILE_MANIFEST.sha256`: checksums of included files.

Large intermediate PLY/VXZ meshes, model weights, entire paper PDFs, private
remote-machine details, and terminal sessions are intentionally outside this
Git repository. The locally archived full experiment data remain separate.
Images assembled from public author examples are labelled as **our local runs**,
not as figures extracted from the papers. Upstream code, assets, weights and
ACL template files retain their respective upstream terms.

## 中文说明

本仓库收录三篇论文的**部分复现**材料。新增结果见
[`results/2026-12-03/`](results/2026-12-03/)：六个 CO3Dv2 物体的跨阶段结果、
两种分辨率的 O-Voxel 指标，以及 AR3D-R1 公开基座与单阶段权重的八组配对。
本次仅更新实验成果，没有新增报告。仍未完成原论文完整基准、材质分支或
强化学习训练消融；自选物体不能直接与论文测试集的总体均值排名。

See the report for paper citations, exact protocol, limitations, and qualitative observations.
