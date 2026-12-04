# AR3D-R1 公开基座与公开 RL 权重的配对对照

2026-12-03，在 Ubuntu 22.04、RTX 4090 24 GB 的远程机器上执行。比较对象是作者训练脚本指定的 [ShapeLLM-7B-Omni 基座](https://huggingface.co/yejunliang23/ShapeLLM-7B-omni)与公开的 AR3D-R1 单阶段权重；**没有重新训练 Hi-GRPO，也没有做论文的完整奖励模型评测或排行榜复现**。[作者训练脚本](https://github.com/Ivan-Tang-3D/3DGen-R1/blob/main/src/scripts/run_grpo_3d.sh)分配 1 张 GPU 给奖励模型、7 张 GPU 给训练，与本机单卡条件不同。

## 实际运行范围

- 4 个固定提示词（玫瑰、茶壶、灯笼、推车）× 2 个随机种子（42、43）× 2 套公开权重，共 **16 个输出、8 组配对**。
- 每次运行保存完整文本响应、1024 个 mesh token、VQ 解码后的稀疏坐标、TRELLIS 表面生成后的 GLB、四个固定视角渲染和各阶段统计。两套模型使用相同提示词、种子、采样参数、VQ 与表面生成组件。
- 官方代码提交为 `204b808ce041feaa80f497096aaa10365a76b390`；基座快照为 `b9922e4feb9bfbffe5f1c9941146b8a8f1fb124e`，RL 快照为 `e4d0e00071e68837fbe1b1f820d6966a8aed99ee`。
- `aggregate_paired_control.py` 对全部 16 个输出核对了 token 数量和范围、原始响应、稀疏坐标及 GLB 的 SHA-256：**16/16 通过**。逐例读数见 `paired_summary.csv`、`integrity_checks.json`；原始数据见 `paired/`，下载归档为 `paired_bundle.tar.gz`。

## 可直接看到的现象

| 配对案例 | 视觉观察（固定四视角） |
|---|---|
| 玫瑰，种子 42、43 | 两套权重都生成了红花和绿茎，也都生成了叶子，违反提示词的“without leaves”。 |
| 灯笼，种子 43 | 基座图可辨认顶部空心环；公开 RL 权重图的顶部更像实心把手，空心环属性不清晰。 |
| 推车，种子 43 | 基座图有木色车体和较长的前伸杆；公开 RL 权重图整体偏深灰，前伸杆不明显。 |
| 其他案例 | 茶壶的盖子、出水嘴和把手及灯笼的玻璃面板有不同程度的形状和材质误差；没有稳定的单向优势。 |

以上是人工视觉观察，**不是盲评得分，也不是论文奖励分数**。最初的匿名拼图误把模型名嵌在子图标题中，我已重做 `blind_figures/` 为无模型名的原始视角图；但本人已看到泄露的四个案例，所以不能把本人评价写成严格盲评。`blind_attribute_labels.csv` 留空，供另一名未看过映射的人独立标注。揭盲映射存于 `blind_key.json`。

图见 `comparison_figures/`（明确模型名称）和 `blind_figures/`（候选 A/B）。例如：

![玫瑰 seed 42 对照](comparison_figures/rose_seed42.png)

**解释边界：**这组实验比较两个公开检查点在 8 个自定配对输入上的生成结果。虽然公开 RL 权重与基座的 token 和图形可比较，但没有相同训练过程的无 RL 重训对照，不能单靠这组输出证明 Hi-GRPO 的因果增益。token 位置差异也不是质量指标。

## 复查入口

1. 运行 `python aggregate_paired_control.py`，重新生成完整性核查和对照图。
2. 打开 `paired/<base或rl>/<提示词>/seed_<数字>/` 检查 `tokens_stats.json`、`raw_response.txt`、`mesh_tokens.json`、`vq_stats.json`、`surface_stats.json`、`asset.glb` 和 `render/`。
3. `run_paired_control.py` 是远程实际运行的脚本；`render_all_evidence.py` 是固定视角渲染脚本。旧单例预试验图 `rose_base_vs_rl_seed42.png` 作为历史记录单独保留，不计入成组样本之外。
