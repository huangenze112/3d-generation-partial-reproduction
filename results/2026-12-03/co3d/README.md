# 真实照片输入的 TRELLIS → O-Voxel 跨阶段分析

2026-12-03，在 Ubuntu 22.04、RTX 4090 24 GB 的远程机器上执行。照片来自 [CO3Dv2 官方单序列子集](https://github.com/facebookresearch/co3d)，与论文自己的评测图片及训练排除集并不相同。输入选择和预处理规则记录于 `prepare_co3d_inputs.py` 与 `co3d_inputs_v2_20261203/manifest.json`，每张源图片、遮罩和处理后的输入都有 SHA-256。图片及两个留出视角见 `co3d_inputs_v2_20261203/`。

## 实际运行范围与结果

1. 从瓶子、杯子、玩具巴士和三盆植物共 **6 个独立物体序列**各选 1 张照片。每张使用种子 42、43 运行 TRELLIS，得到 **12 个 GLB 网格**；均保存统计、源输入哈希和四视角图。照片到生成网格的直观核对见 `co3d_real_photo_evidence_sheet.png`。图中的留出照片没有按生成网格相机配准，因此仅作定性检查，不计算 PSNR。
2. 对每个生成网格做 O-Voxel **256³ 和 512³ 直接转换**，共 24 次；以该 TRELLIS 网格为参照，按 `repro_paper_mesh_distance.py` 每侧采样 100 万点，计算形状 Mesh Distance（MD × 10⁶）与 F-score（脚本的平方距离阈值为 `1e-8`）。12/12 个配对网格在 512³ 下 MD 更低。按独立物体先对两个种子求均值、再对 6 个物体求均值，MD 从 **0.17048** 降到 **0.02831**，F-score 从 **0.66143** 升至 **0.84883**；`.vxz` 平均大小从 **1.51 MB** 增至 **5.76 MB**。逐例与分组数据见 `co3d_ovoxel_20261203/summary.csv`、`co3d_per_object_summary.csv` 和 `co3d_summary.json`。
3. 每个物体仅取种子 42，在 256³/512³ 的直接转换结果上运行官方 **形状 SC-VAE 编码与解码**，共 12 次。相对同一 TRELLIS 输入网格，12/12 次 SC-VAE 的 MD 都高于直接转换，F-score 都低于直接转换。256³ 六物体均值：MD **0.15665 → 0.76016**，F-score **0.70594 → 0.33438**；512³：MD **0.02016 → 0.13986**，F-score **0.89111 → 0.63253**。512³ 的指标已按直接转换相同的采样种子重算。逐例结果见 `co3d_scvae_20261203/summary.csv`、`co3d_scvae_summary.csv`。

![真实照片与生成模型](co3d_real_photo_evidence_sheet.png)

![O-Voxel 分辨率对照](co3d_ovoxel_tradeoff.png)

![直接转换与形状 SC-VAE 对照](co3d_scvae_vs_direct.png)

## 解释边界与负面证据

- **MD 和 F-score 衡量转换/压缩相对于 TRELLIS 已生成网格的形状偏差；不衡量从真实照片预测 3D 的准确性。**生成图中，瓶子的透明质感变为较不透明的棕色、杯口空腔表现有限，植物细枝叶和花盆出现简化或形状误差。这些是直观观察，不是相机配准后的定量结论。
- 这批资产并非 O-Voxel 论文的随机测试集；只运行了直接转换和形状 SC-VAE，不含图像条件完整生成、材质 SC-VAE、法线图和外表面专项指标。不能将这里的均值与论文主表作同一数据集的性能排名。
- 256³ 与 512³ 的文件大小、指标和压缩损失是当前 6 个物体的观察；两个种子来自同一照片，统计单位应为 **6 个物体序列**。
- 第一轮 O-Voxel 执行因 `PYTHONPATH` 遮住已编译 `o_voxel` 扩展而失败，修正环境后 12/12 个网格均成功；第一次失败日志与重跑日志保留在 `../remote_run_logs_2026-12-03/`。SC-VAE 初次因快照路径多写一个字符而在启动前失败，修正后 12/12 次完成。未把失败轮当成有效测量。

## 复查入口

- `run_co3d_trellis.py`、`run_co3d_ovoxel.py`、`run_co3d_scvae.py` 为远程实际运行脚本；`aggregate_co3d_results.py`、`aggregate_scvae_results.py` 可本地重算汇总和图。
- `co3d_trellis_20261203/` 保存 12 个 GLB、渲染与统计；`co3d_ovoxel_20261203/` 保存逐例 `.vxz`、指标与日志；`co3d_scvae_20261203/` 保存潜变量、指标、修正方向的代表案例渲染与日志。体积较大的 `.ply` 网格留在远程 `/home/ubuntu/repro/`，本地包未复制；它们可由所附 `.vxz`、模型权重与脚本重新产生。三个打包文件为 `co3d_trellis_bundle.tar.gz`、`co3d_ovoxel_bundle.tar.gz`、`co3d_scvae_bundle_matched.tar.gz`。
- `validate_evidence_chain.py` 重算了照片输入、GLB、指标与潜变量之间的交叉核对；结果为 **66/66 项通过**，详见 `evidence_chain_validation.json`。
- `co3d_inputs_v2_20261203/manifest.json` 包含原始 CO3Dv2 下载地址及哈希。原有一张**合成茶壶图片**的三种子流程试验仍保留于 `pilot_summary.json`、`teapot_direct_conversion_pilot.png`，其每侧 5 万点的几何距离定义与本次指标不同，不混入上述均值。
