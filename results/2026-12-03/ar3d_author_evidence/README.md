# AR3D-R1 作者示例：从提示词到 GLB 的完整推理证据链（2026-12-03）

本目录记录**实际在 Ubuntu 22.04 / RTX 4090 24 GB 上运行的公开 one-step 推理**，输入为作者仓库 `example/example.csv` 第一条红玫瑰提示词。两次运行仅改变随机种子（42、43），其余模型与参数相同。作者仓库提交为 `204b808ce041feaa80f497096aaa10365a76b390`；公开 AR3D-R1 模型缓存修订为 `e4d0e00071e68837fbe1b1f820d6966a8aed99ee`。这不是 Hi-GRPO 训练重跑，也不是有/无强化学习消融。

## 作者输入与参考资产

原始提示词来自 `ar3d_evidence_20261203/author_example.csv`，作者样例 ID 为 `09566ece30a78b841ff9750abe8652b1841db0cfecc092da1f540bde33989532`：

> A deep red rose with smooth, gently curled petals, a long, slender green stem, and a minimalistic form without leaves or thorns.

脚本按作者 `demo.py` 的格式添加前缀 `Please generate a 3D mesh based on the prompt I provided:`。作者仓库附有参考 `mesh.ply` 和 24 张视角图，保存在 `author_reference/09566.../`。它们是仓库示例资产，**不是论文评测集的随机样本**。

## 实际执行的五个阶段

![作者示例的推理证据链](ar3d_inference_chain.png)

1. **AR3D-R1 one-step 检查点生成 mesh token**：运行 `remote_ar3d_rose_evidence.py tokens`，使用 `IvanTang/3DGen-R1` 公开模型。参数：`max_new_tokens=2048`、`top_k=8192`、`top_p=0.7`、`temperature=0.7`。保存未经改写的 `raw_response.txt`、解析出的 `mesh_tokens.json`、`tokens_stats.json` 和阶段日志。两次均得到 1,024 个 ID，全部在 `[0,8191]`。
2. **VQ 解码稀疏结构**：使用公开 `yejunliang23/3DVQVAE` 权重调用作者 `Inference._decode_mesh`。保存 `sparse_coords.npy`（无 pickle）、`vq_stats.json` 和阶段日志。输出张量含 batch 列，形状分别为 `(2449,4)`、`(2534,4)`；各行唯一。
3. **文本条件表面生成**：将这些坐标送入作者推理代码所用的 TRELLIS text pipeline，获取网格与 Gaussian 表示。保存导出前的 `surface_before_export.ply`。
4. **网格简化、纹理烘焙与 GLB 导出**：按前期成功的公开推理链调用 `postprocessing_utils.to_glb(..., simplify=0.95, texture_size=1024)`，保存 `generated_rose.glb` 和 `surface_stats.json`。
5. **四视角渲染**：`remote_render_rose_evidence.py` 以相同的四个正交相机分别渲染两份生成 GLB，保存每视角 PNG、`montage.png`、`render_metadata.json`。参考网格也被渲染以检查形状；由于该 PLY 在此渲染器中材质未完整呈现，下面的**彩色参考**采用仓库原始 `012.png`。

| 随机种子 | mesh token | 不同 token ID | VQ 稀疏坐标 | 原始表面面数 | 最终 GLB 面数 |
|---:|---:|---:|---:|---:|---:|
| 42 | 1,024 | 310 | 2,449 | 99,408 | 4,585 |
| 43 | 1,024 | 317 | 2,534 | 94,744 | 4,348 |

更完整的逐阶段耗时和哈希在 `two_seed_summary.csv`、两份 `*_stats.json` 及 `manifest.json`。模型首次加载时间受缓存影响，不据这两次运行比较模型速度。`ar3d_evidence_20261203.tar.gz` 是从远程机器取回的原始结果归档，阶段日志未删改。

## 与作者参考图的对照和负面结果

![作者参考与两次生成](rose_author_vs_generated.png)

两次生成都呈现了**红色花冠与细长绿色茎**；两次也都出现了**明显的绿叶**，与提示词中 `without leaves` 相矛盾。这是对作者仓库示例的可见细节失配，不应因为玫瑰整体可辨而忽略。是否存在细小刺、花瓣曲率是否严格满足描述，不能仅由当前图片可靠判定，故不作量化判断。

对照图的彩色参考来自作者原始 `012.png`，生成图来自我们的固定相机。三个对象各自为展示而裁剪缩放，**不是相机严格配准或逐像素评测**。文本生成可以对应多个合理 3D 形状，作者提供的参考网格也不是这两个随机种子的唯一正确答案，因此没有把它们强行配准后报一个容易误导的 Chamfer Distance。

## 与论文结果的对应边界

本次实际验证的是公开推理检查点能否从作者提示词走完整条链，以及同一提示词在两次采样中的具体属性表现。论文关于 Hi-GRPO、奖励设计与整体指标提升的结论，需要同基座、同数据、同评测条件下的**有/无 RL 对照**才能检验；公开的 one-step 推理权重和两张生成图不能构成这种因果证据。论文的集合指标也不能用本目录的单个作者示例代替。

前期已经运行的官方 `inference.py` 汽车示例仍在 `../复现实验结果_2026-12-01/` 和 `../复现实验深化_2026-12-01/3DGen-R1/`，自选茶壶、灯笼、推车提示词在 `../非TRELLIS补充复现_2026-12-01/` 与 `../三篇论文追加实验_2026-12-01/`。本目录增加的是**作者 CSV 中带参考网格/图片的玫瑰样例、双随机种子、全部中间阶段及负面可视化**。

## 文件与复跑入口

- 推理脚本：`remote_ar3d_rose_evidence.py`；依次执行 `tokens`、`vq`、`surface`，每阶段单独进程以释放显存。
- 渲染脚本：`remote_render_rose_evidence.py`；图表和校验文件生成脚本：`build_evidence.py`。
- 原始阶段文件：`ar3d_evidence_20261203/rose_seed42/`、`rose_seed43/`；作者原始图/网格：`author_reference/09566.../`。
- 原始日志：`ar3d_evidence_20261203/*_tokens.log`、`*_vq.log`、`*_surface.log`、`*_render.log`。
- 哈希：`manifest.json`。`validate_evidence.py` 已对两次运行的原始响应、1,024 个 token、坐标形状和哈希、GLB 哈希、面数及纹理存在性执行 **20 项校验**，结果见 `validation.json`。如需核验某个推理文件，从原始归档解压后计算 SHA-256，与表内记录比较。

论文原文在 `../../论文PDF/AR3D-R1_CVPR2026.pdf`；本实验没有改动该 PDF 或现有综述正文。
