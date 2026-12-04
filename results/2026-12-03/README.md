# Additional experiment results (2026-12-03)

This directory contains results and evidence files from the later partial reproduction. It does not include reports or paper PDFs. The experiments ran on one rented NVIDIA RTX 4090 (24 GB) with public code and weights. Files are grouped by experiment:

| Directory | Experiment | Main entry points |
|---|---|---|
| [`co3d/`](co3d/) | Six public CO3Dv2 object sequences, two TRELLIS seeds per input, direct O-Voxel conversion at 256³/512³, and shape SC-VAE on seed 42 | [`co3d_ovoxel_20261203/summary.csv`](co3d/co3d_ovoxel_20261203/summary.csv), [`co3d_scvae_20261203/summary.csv`](co3d/co3d_scvae_20261203/summary.csv), [`evidence_chain_validation.json`](co3d/evidence_chain_validation.json) |
| [`ar3d_pairs/`](ar3d_pairs/) | ShapeLLM-Omni public base versus AR3D-R1 public single-stage weights, four prompts × two seeds, eight pairs and sixteen GLBs | [`paired_summary.csv`](ar3d_pairs/paired_summary.csv), [`integrity_checks.json`](ar3d_pairs/integrity_checks.json), [`paired/`](ar3d_pairs/paired/) |
| [`ar3d_author_evidence/`](ar3d_author_evidence/) | Additional locally run author-example chain and two-seed evidence | [`manifest.json`](ar3d_author_evidence/manifest.json), [`two_seed_summary.csv`](ar3d_author_evidence/two_seed_summary.csv), [`validation.json`](ar3d_author_evidence/validation.json) |

The CO3Dv2 input photos, masks, selected held-out views, processed inputs, hashes, and generated TRELLIS GLBs are in `co3d/co3d_inputs_v2_20261203/` and `co3d/co3d_trellis_20261203/`. The O-Voxel directory contains per-case geometry JSON and aggregate CSV; the shape SC-VAE directory contains per-case metrics, latents, and fixed-view comparison renders. Large intermediate `.vxz` voxel files, compressed duplicate archives, model weights, and terminal sessions remain in the separate local data archive. The omitted files are not required to read the included tables, but are required to reconstruct the exact intermediate voxel assets.

**Measured results.** Across the twelve same-mesh CO3Dv2 conversion pairs, Mesh Distance was lower at 512³ than at 256³. Averaging the two seeds within each of six objects, mean MD × 10⁶ changed from 0.17048 to 0.02831, while mean `.vxz` size changed from 1.51 MB to 5.76 MB. On the six seed-42 meshes at both resolutions, all twelve shape SC-VAE reconstructions had higher MD and lower F-score than direct conversion. These measurements compare each output to its corresponding TRELLIS-generated input mesh, not to the unknown true geometry of the photographed object.

**Public-checkpoint comparison.** `ar3d_pairs/paired/` contains raw responses, mesh tokens, sparse coordinates, GLBs, and fixed-view renders for sixteen outputs. The same prompt, seed, sampling settings, VQ decoder, and surface components were used for each base/RL pair. The integrity file records 16/16 valid outputs. Visible attributes show both fulfilled and omitted requirements; this paired inference does not isolate a causal effect of reinforcement learning or reproduce the paper's full MME-3DR benchmark.

Source: [CO3Dv2](https://github.com/facebookresearch/co3d); upstream models: [TRELLIS](https://github.com/microsoft/TRELLIS), [TRELLIS.2/O-Voxel](https://github.com/microsoft/TRELLIS.2), and [AR3D-R1](https://github.com/Ivan-Tang-3D/3DGen-R1). Source data and third-party assets retain their upstream terms.
