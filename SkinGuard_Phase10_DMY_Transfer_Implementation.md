# SkinGuard Phase 10：DMY 架构迁移与同条件验证

**执行对象：Codex / 本地或集群 Agent**  
**版本：2026-12-14，执行前冻结**  
**性质：新架构迁移验证，不重开 Phase 9 的旧 P1，不重做整个项目。**

## 0. 任务与最终交付

在我们自己的 `skinguard-phase4` 上新建隔离实验分支 `phase10-dmy-transfer`，借鉴 `dmy-organize` 的 Phase 10 Round 2，使用原有 PAD-UFES-20、冻结的视觉编码器和 Phase 9 本地多模态模型，检验 DMY 架构是否能在**同一批初筛阴性病例、同一人工复核名额、可比较推理成本**下超越已有结果。

必须回答三个问题：

1. **H1（机制迁移）**：对比式 CaseRAG 是否比同一 VLM 直接看图产生更有效的漏诊证据？优势是否来自相似参考图像，而非只是标签提示、医学提示或更多输入？
2. **H2（整体迁移）**：固定 S04 数值基线后加入 CaseRAG，能否稳定超过 S04、Phase 9 的零样本视觉融合、历史最佳候选，以及强非 LLM 检索对照？
3. **H3（流程移植）**：DMY 的训练侧堆叠、FairCal、选择性调用和排序后解释，在 PAD 上是否分别可用、值得保留？不要求所有附加组件有效才承认 H1/H2，但不得把未验证的模块宣传为已有效。

只允许本阶段内的有限修复与预登记对照。最终必须给出 `ADOPT_CORE_DEV`、`ADOPT_CORE_DEV_WITH_UNCERTAINTY`、`PROMISING_NOT_READY`、`KEEP_OLD` 或 `BLOCKED` 之一，并附可复核依据。即使结果为负，也要正常完成并停止；不得自动进入下一阶段。

---

## 1. 执行前必须重新阅读两条分支

### 1.1 固定代码来源（已经核对 GitHub 分支差异）

仓库：https://github.com/shuimoniang/SkinGuard

| 分支 | 本说明书核对时 HEAD |
|---|---|
| `skinguard-phase4` | `1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6` |
| `dmy-organize` | `02a051db01ced0922d22e067aaba7b683a278298` |

DMY 相对我们的分支 ahead 3、behind 0，merge base 为上述 `1d8e152`。它不是另一个完全独立的实现，而是在我们 Phase 9 之上的扩展。不要将 DMY 中继承的 Phase 1–9 报告误认为新增成果。

先用只读 Git 指令检查本地状态；如需 fetch，只拉取代码，不覆盖本地未提交文件，不对远程分支 push。示例：

```bash
git status --short
git remote -v
git fetch origin skinguard-phase4 dmy-organize
git rev-parse origin/skinguard-phase4 origin/dmy-organize
git merge-base origin/skinguard-phase4 origin/dmy-organize
git diff --stat 1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6..02a051db01ced0922d22e067aaba7b683a278298
git log --oneline 1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6..02a051db01ced0922d22e067aaba7b683a278298
```

通过 `git show <SHA>:<path>` 阅读原文件，无需 checkout 或 merge DMY；如本地状态干净，或已由用户明确认可新的工作树，才创建独立工作树/实验分支。历史 `.runtime` 只读复用（必要时设置路径或安全链接）。如果远端 HEAD 更新，记录差异，但仍以这里锁定的两个 commit 为此次对照，不静默更换目标。

### 1.2 DMY 必读源码和结果

- `docs/PHASE10_MIRROR_DESIGN.md`；`docs/SkinGuard_迭代改进方案与实测报告.md`；`docs/CLEANUP_PHASE10.md`。
- `src/skinguard/vlm_audit.py`：`preprocess_image`、`_extract_ab_logprobs`、`vlm_logodds_score`、`_caserag_messages`、`vlm_caserag_logodds_score`、`peri_lesional_ita_stats`、`vlm_anchored_skin_tone`、`vlm_grounded_brief`。
- `scripts/phase10_ddi_benchmark.py`：`load_clean_split`、`_tta_views`、`extract_or_load_embeddings`、`fit_vision_head`、`fit_stack_on_train`、`combined_norm_vecs`、`compute_knn_logits`、`fit_vision_skin_tone_estimator`、`retrieve_refs`、`fit_cal45_fusion`、`compute_faircal_offsets`、`apply_faircal`、`find_spec80_operating_point`、`evaluate_arms`、`generate_top_k_briefs`、`main`。
- `src/skinguard/llm_client.py`：仅作为理解 API 实现的参考，不接入外部 API。
- `tests/test_vlm_audit.py`、`tests/test_llm_client.py`；`phase10/{cal45_diagnostics.json,round2_diagnostics.json,ddi_benchmark_summary.csv,ddi_skin_tone_breakdown.csv,preflight_gate.json,ddi_test_predictions.csv}`。

### 1.3 我们必读源码、冻结记录与本地输入

- `phase6/P0/{P0_ACCEPTANCE.md,AGENT_REVIEW_PHASE6_P0.md,frozen.json,selection_lock.json}`。
- `phase7/P1/{AGENT_REVIEW_PHASE7_P1.md,P1_PROTOCOL_LOCK.json,P1_FROZEN.json}`；`phase8/P1_repair/{AGENT_REVIEW_PHASE8_P1.md,P8_FROZEN.json}`。
- `phase9/Final_rescue/{AGENT_REVIEW_PHASE9.md,P9_PROTOCOL_LOCK.json,P9_ACCEPTANCE.md,P9_FROZEN.json,P9_SELECTION_LOCK.json,P9_PRIMARY_LOCK.json,P9_FUSION.csv,P9_FOLDS.csv,P9_PAIRWISE.csv,P9_K_CURVES.csv,P9_SKIN_SUMMARY.csv,P9_VISUAL_SIGNAL.csv,P9_REPRODUCTION.md}`。
- `scripts/{phase4_nested.py,phase7_roles.py,phase7_common.py,phase7_baselines.py,phase8_images.py,phase9_core.py,phase9_prepare.py,phase9_gpu.py,phase9_signal.py,phase9_oof.py,phase9_refs.py,phase9_select.py,phase9_evaluate.py,verify_phase9.py}`。
- `src/skinguard/{vision.py,data.py,phase4_development.py,phase6_heads.py,phase3_monet.py}`。
- 私有运行时：`.runtime/phase4/nested_predictions.json`、`.runtime/phase6_p0/{inner.json,bank.json,eligible.json,roles.json,run1/}`、`.runtime/phase7_p1/{base0.json...base3.json,fit0.json...fit3.json}`、`.runtime/phase9_final_rescue/{images.json,components.json,signal.json,refs0.json...refs3.json,rank0.json...rank3.json}` 及历史图片、模型权重、特征缓存；路径以实际冻结清单和源码为准。`reports/phase9_final_rescue` 等可能为链接，解析并验证目标，不自行制造缺失的缓存。

G0 产物 `BRANCH_AUDIT.md`：注明两个 commit、实际文件/函数/行号或 blob hash、架构差异、移植接口、数据角色、旧结果复算情况。不能仅凭本说明书推测代码；任何与实际代码冲突处先记录并在不改变科研约束前提下修正实现。

### 1.4 已核对的差异账本：逐项处理，而非全量复制

| 模块 | 我们 Phase 9 | DMY Phase 10 Round 2 | 本轮处理 |
|---|---|---|---|
| 数据 | PAD 1512 开发单位，分组嵌套 4 折 | DDI 清洗后 651，561 训练/检索、90 测试，训练侧 cal-45 | 原 PAD 和原外折不变；把 cal-45 思路改为原外折内部预定校准角色 |
| 传统数值基座 | F=EfficientNet-B0；D=DINOv2；M=MONET；S04=F/M，S06=F/D/M 线性头 | 冻结 ImageNet ResNet50、ViT-B/16，raw/TTA 四路分类头、较宽 L2 网格、OOF stacking | 旧头与分数全部保留；新建同 F/D/M 的训练侧堆叠镜像，不引入 ResNet/ViT |
| VLM | 本地 Qwen3.5-9B、全词表 A/B logits、互换平均，单图 | 报告为 API Qwen-3.8，top_logprobs A/B 互换、多图 | 保持我们的本地 VLM 权重/推理格式；新增多图 adapter，原单图为对照 |
| RAG | Phase 7/8 查 StatPearls 通用文本；Phase 9 不新增 RAG | 特征余弦检索：top4 / same_tone_2plus2 / contrastive_2m2b；最终采用两恶两良交替，加参考诊断、肤色与医学提示 | 核心移植，PAD 训练病例检索；同组件严格排除；诊断证据如实标注 |
| 融合 | S04 或 S06 + 单图 V，标准化 LR/秩融合 | Numeric_Stack + CaseRAG，校准集拟合 LR、正权混合备选 | S04+CaseRAG 主方案；同公式无 V、单图、kNN、参考破坏消融；其他镜像为预定次要方案 |
| 公平性 | 肤色分组描述，样本有限 | ITA + 视觉肤色估计；预测组良性分数 q80 偏移，经验收缩 FairCal | 条件移植；未知与小组不强拟合，真实目标肤色不得进入推理 |
| 选择性路由 | P0 有固定预算动态证据获取 | 预测深肤色或数值概率靠近 0.5；先全量算 VLM，再掩码模拟 | 后置诊断；固定规则与原 P0 可比较，实施真正调用前门控或明确记为缓存重放 |
| 解释 | 有证据卡和回放 | Top-18 结构化 brief，不改变排序 | 改为本轮真实阴性 Top-K 小样本解释，后置且哈希核对排序不变 |
| 工程 | Phase 1–9 完整历史 | 归档/删除旧脚本、Web 整理、新 API | 不照搬清理、硬编码 Windows 路径、API、Web 改动；保持历史回归通过 |

DMY 主要结果（仅为机制参考，不是我们的验收基线）：DDI 全体 90 例，Numeric_Stack AUROC .7664，VLM_ZeroShot_Crop .6639，VLM_CaseRAG .7823，Fusion_Num_VLM .8352，FairCal 融合 .8326；共同阴性 62、FN 8、K13，CaseRAG 捕获 4，最终融合 3，非 LLM 最优 3。Bootstrap ΔAUROC 区间跨零。不能把 .8352 当成漏诊任务已经胜利。

要避免照搬的问题：DMY 的测试阈值由 `find_spec80_operating_point(y_te, p_rr_te)` 从测试真值确定；同一 test-90 曾用于 Round 1，preflight 的 10 例也在 test-90 内；选择性调用在实际 benchmark 中先全量推理再模拟；其 DDI 域内训练留出测试不等于 PAD→DDI 零样本外部验证。我们保持自己的初筛阈值、组划分和历史验收，不继承这些评价缺陷。

---

## 2. 硬冻结：实验条件不允许改变

### 2.1 模型、数据与任务

- 数据只使用原 PAD-UFES-20 **1512 个历史开发病灶单位**，包含 666 恶性；原 904 个连接组件（组件数由历史记录复核）和代表图像不变。既有未触碰的其他 holdout / DDI / 原 Phase 1 test 不得打开。本轮所谓「新数据集」是相对 DMY 的 DDI 而言；PAD 是我们多次使用的开发集，不是全新独立测试。
- 固定四外折、各原始训练/校准/验证角色、患者/病灶/原始病灶号/文件与像素哈希/近重复连接组件。固定初筛 F 的历史输出和阈值；禁止重算阈值以改善结果。禁止剔除困难样本、改 FN 分母、改诊断标签或挑选更有利的代表图像。
- 固定 F、D、M 原权重和既有模型版本，固定 Qwen3.5-9B 本地 checkpoint `c202236235762e1c871ad0ccb60c8ee5ba337b9a`（以 P9_PROTOCOL_LOCK.json 各文件 SHA256 为准），同 BF16、同 processor/tokenizer、`enable_thinking=False`、eval、无生成采样。禁止引入 Qwen-3.8、远程 GPT、其他模型或微调编码器。本地新增训练仅限数值头、融合和肤色估计；历史基线绝不覆盖。
- 不将任何真实目标图、诊断、患者字段或向量发送外部；禁止调用第三方 API。参考图也只在本地处理。无许可证、数据许可或历史资产则标记阻塞。

### 2.2 主评价总体与旧成绩

| 外折 | 阴性 n | 原始 FN | K=floor(n/5) |
|---|---:|---:|---:|
| 0 | 148 | 19 | 29 |
| 1 | 150 | 18 | 30 |
| 2 | 160 | 24 | 32 |
| 3 | 132 | 20 | 26 |
| 合计 | 590 | 81 | 117 |

每折独立排序和取 K；不能全局排序后取 118，也不能跨折挪复核席位。使用 `phase7_common.order`，SEED=20261213，分数相同则按历史 SHA256 opaque-slot tie-break。外折所有臂必须完整覆盖相同 slots，S04 的缺失 M 三例用历史处理，不可丢弃。

| 历史方案 | 捕获/81 | 说明 |
|---|---:|---|
| V00 / S_nonLLM | 41 | 训练侧预选非 LLM |
| V01 / S04 | 44 | 固定 F/M 数值头，主数值锚点 |
| V02_S06 / S06 | 40 | F/D/M 线性头 |
| V02_S07 / S07 | 36 | 另一数值对照 |
| V02_DM / S05 | 40 | 全观察 H*DM |
| V03 | 46 | 原单图 Qwen 连续信号 |
| V04 | 46 | 原唯一主方案 S04+单图 V |
| V06/V07 | 44/44 | 同配方无 V/错配 V |
| V05 | 47 | 次要 S06+单图 V，历史最好点估计，不得升格成历史主方案 |
| P0 B06/B19/旧反馈 | 38/39/41 | 295 个额外逻辑动作的低成本结果，成本不与全观察直接等同 |

G0 必须使用私有冻结队列与既有 `verify_phase9.py` 等复核。因旧脚本带历史截止检查，不直接重跑会写入原目录的旧入口；优先只读 verifier/独立复算。如果历史资产缺失但可在授权环境从原代码、原权重、原 seed 复现，先复现并核对全部队列和分数；不能只把上述数字硬编码为「已复现」。对不上则停止主对照，给出差异和原因。

---

## 3. 迁移后的架构与数据流

```mermaid
flowchart TD
 A[原 PAD 图像] --> F[冻结 F 初筛和原阈值]
 F --> N[固定外折阴性池]
 N --> B[历史 S04 数值风险]
 N --> E[原 F/D 冻结图像 embedding]
 E --> R[训练侧病例库：2 恶 + 2 良]
 R --> V[本地 Qwen 多图 A/B 对称 logits]
 N --> V
 B --> L[训练侧校准的双信号 LR]
 V --> L
 L --> Q[各外折固定 Top-K 排序]
 N --> G[可选预测肤色]
 G --> C[可选 FairCal]
 L --> C
 C --> Q
 Q --> J[后置结构化解释，不改排名]
```

主路线 `S04 + contrastive CaseRAG + 监督式融合`。传统数值输入与 VLM 输入严格解耦：VLM 不读取 F/D/M 恶性分数、S04 排名、真实标签或其他会锚定判断的字段。F/D embedding 用于检索，不因此宣称视觉分支统计独立。

本轮先验证**全观察**条件的有效性；只有核心改善后才验证是否可以低成本调用。CaseRAG 是一项新视觉工具，不再让 LLM 担任自主排序或文献代理。旧 MedRAG/Agent 仅保留历史对照，不重复 Phase 7–8。

---

## 4. 数据隔离与训练侧校准（必须先实现）

记外折 f 的训练侧组件集合为 T_f，外折评估集合为 H_f。沿用 `.runtime/phase4/nested_predictions.json` 和 `.runtime/phase6_p0/inner.json` 的原角色，不新增外部数据或新随机外折。

**固定低成本校准设计（借鉴 cal-45 而不照抄 DDI 配额）**：每个外折选原有 inner fold 0 的 held-inner 全部组件为 C_f，其他外折训练组件为 R_f = T_f minus C_f。校准查询只取 C_f 内原有 OOF 初筛阴性，标签来自本外折训练角色；参考库用 R_f 的全部合法有标签病灶（不限于原初筛阴性），外折 H_f 查询也只用 R_f。C_f 与 R_f/H_f 组件严格互斥；这样校准和外折使用相同参考库规模，并且校准对象绝不会出现在任何校准/外折检索库。禁止为凑配额窥看 H_f。不要使用 DMY 固定每肤色 5 恶 10 良的配额，PAD 不能支持。

- C_f 的数值基线用 Phase 9 fold-local `refs{f}.json[str(f)]["train"]` 中与既有 inner0 验证 slots 一致的 OOF S04/S06；逐项检查 `phase9_refs.py` 的 `outer_train.update(val)`、`inner[f-0]["outer_hold"]` 和组件角色，证明它没有用 C_f 组件训练自身预测。H_f 用原 `base{f}.json` 的冻结 S04/S06。校准侧和外折侧上游训练规模可不同，记录其分布差异；禁止用 H_f 调整尺度。
- 使用真正的 train-only OOF 预处理、标准化、监督融合。对校准 query 的 VLM 参考图只能来自 R_f；如做附加 OOF stacking，任何 inner/更深验证的参考库及上游头必须排除当前验证组件，不能直接复用整个 T_f 的特征分数而造成上游标签泄漏。冻结无监督逐图 encoder embedding 可跨角色缓存，带标签模型、邻居标签、统计量不可跨角色共享。
- 校准 C_f 至少有 30 个阴性、正负各 >=5，且参考库有至少 2 个互异组件的每类。若不满足，按预登记固定顺序 inner0→1→2→3 选择第一个仅在训练侧满足的 C_f；记录所有计数与理由，锁后不得调整。全不满足则 `BLOCKED_CALIBRATION`，不临时在 H_f 拟合。也不使用目标标签或目标真实肤色挑选/剔除查询。
- `label` 与 `diagnostic` 只能在训练侧受信进程取用；原 PAD 的 y 由诊断映射，不等同所有病例均有病理活检。若可信原 metadata 含诊断名与活检确认状态，按原病灶映射核实并如实向 VLM描述 `reference diagnosis / dataset label / biopsy status if documented`。没有确证的不得声称活检确认。目标病种、恶性标签、原始 ID、患者信息、真实肤色、临床病史一律不输入 VLM。参考肤色只在来源有记录时附上、缺失写 unknown，不推测。
- 检索索引每外折单独构建：允许集合、组件、图像 SHA、embedding SHA、标签来源、选择规则与生成时间写 manifest。每次请求前断言 query 与 refs 不共享组件、patient/lesion/raw lesion、已知 exact/dHash；四个参考从互异组件获取。对于历史未人工核验的近重复候选，如果可能跨组，额外禁止作为 query-reference pair（不改历史评估集），记录限制。
- 外折真值仅交给独立 evaluator。训练、检索、VLM、融合、路由都不加载 H_f 的 y。用 opaque slots/role adapter 将私有输入隔离。单测模拟诱导泄漏，至少覆盖跨外折、同组件、self、错缓存、未授权元数据、未知标签。

每外折锁 `roles.json`，包含 R_f/C_f/H_f hash、所有 query 集合和 counts（H_f 的 FN 分布沿历史锁核对，由 evaluator 完成），不得将训练标签和目标真值存进公开文件。

---

## 5. 核心实现：Contrastive CaseRAG

### 5.1 检索向量

从现有 `get_embeddings(root,"base")` / `get_embeddings(root,"second")` 读每个合法病灶的 F、D 图像向量。核验对应 encoder revision、预处理和图像代表 ID。若缓存不全，使用原 encoder 和其原预处理补算缺失，保存新目录；不替换原 embedding。

DMY 的 `combined_norm_vecs` 为分支分别 L2 normalize，concat，再整体 normalize。按同一方法定义：

```
z(x) = L2Norm(concat(L2Norm(F_embed(x)), L2Norm(D_embed(x))))
sim(x,r) = dot(z(x),z(r))
```

主实验只用既有 raw embedding，不因为 TTA 额外改变检索器；DMY 式 TTA 为后续数值镜像的次要消融。不要把分类概率或 12 维 MONET 概念当作 F/D 高维 embedding。MONET 仍在原 S04/S06 中使用。

固定 `contrastive_2m2b`：从 R_f 按 cosine 排序，选两个不同组件恶性和两个不同组件良性，按 M1,B1,M2,B2 交替；相同相似度用锁定 hash tie-break。普通 top4、同预测肤色取一恶一良再补足 top4 是 DMY 的其他模式，不能在外折看结果后改为主方案。相似度只决定近邻，不代表恶性概率。

### 5.2 多图输入与本地推理

从 `phase9_prepare.py` 已核验的 512px JPEG 及原图 manifest 取图。新增 DMY 预处理函数：EXIF 转正、透明通道白底 RGB、去元数据、Lanczos、目标图相对中心裁剪 [0.08,0.08,0.92,0.92] 后最长边 512 JPEG q95，参考图最长边 384 JPEG q90（禁止盲称中心裁剪为真实病灶 ROI）。尽量用原始授权代表图一次编码，避免历史 JPEG 二次压缩；主实验各新臂目标图像 hash 必须相同。历史 V03/V04 使用原全图，保留；另外计算同裁剪单图对照排除预处理效应。记录 RGBA 实际比例，若裁剪切除病灶风险，有限预检可记录但不得根据 H_f 标签选 crop。

本地 Qwen 多图模板参考 `phase9_gpu.py` 与 DMY `_caserag_messages`，构造 4 组 `reference text + image`，然后 `target text + image`，再接两个等价 A/B 选项。不要将五张图拼接成单张拼贴替代真正多图输入；若 processor 无法可靠匹配 image placeholders/grid，先修复，仍不能运行即 BLOCKED。

参考文字可包含排序位置、真实训练侧相似度、dataset benign/malignant、经验证的诊断名称/肤色/病理来源；不含训练病例唯一 ID。固定通用医学提示：对比形态、边界与色素分布，良性疾病也可能呈色素变化，不以颜色深浅单独决定恶性，不臆测未观察征象。不要照搬 DMY 针对 DDI 病种构成编写的特殊疾病列表；它可能与 PAD 不匹配。保持该通用提示在新单图和各 CaseRAG 对照中一致（单图去掉不适用的参考语句）。

模板示例（真正实现以锁定英文 prompt 文件为准）：

```
Reference 1. Dataset label: MALIGNANT. Diagnosis: [verified or unknown].
[reference image]
Reference 2. Dataset label: BENIGN. ...
[reference image]
Reference 3 ... [image]
Reference 4 ... [image]
Target lesion photograph. True diagnosis unknown. [target image]
Compare visible morphology, borders and pigmentation with the available
reference examples. Examples are not evidence of the target's true diagnosis.
Do not infer biopsy, history or other unseen clinical findings.
A: additional review for possible missed malignancy is warranted by the visible evidence.
B: visible evidence does not particularly support missed malignancy.
These are comparative research labels, not a clinical diagnosis. Select A or B.
```

第二次前向只交换 A/B 含义，固定参考顺序、目标、其他文字和输入图。使用完整词表最后 token logits `l_A,l_B` 而非自然语言 0–100。沿用 Phase 9 验证 A/B token 的上下文边界与 tokenizer ID，固定 logits 计算：

```
s = ((l_A_forward-l_B_forward) + (l_B_swapped-l_A_swapped))/2
```

若采用多 token 备选形式须先证明与旧 scorer 兼容并在校准前冻结；默认用原 Phase 9 两个单 token，full logits 无 API top-k 截断。不要改 BF16 为新量化方式，也不要为增加分值离散度加随机噪声。记录 A/B 两侧、交换相关、tie 数、边界平局、输入 token、image grid、GPU 时间、显存、缓存命中和失败。P9 单图 scorer 的旧缓存只允许完全同图同 prompt 同模型条件复用。

cache key 至少包括 outer fold、reference-pool hash、query image hash、按序参考图 hash、参考文字/标签 hash、prompt version、预处理 hash、模型和 tokenizer SHA、精度与 A/B orientation。对照臂不得误用真实臂缓存。原始私有图片、raw metadata、完整文本和日志不进入 Git。

### 5.3 必做对照：分离参考图像、相似性与标签

全部沿用同一 C_f、H_f、VLM、目标图、A/B scorer 和固定 prompt，除明确写出的改变外保持一致。每次 query 的随机参考固定由 SHA256(seed, fold, slot, arm) 派生，不依赖目标标签。

| 信号 ID | 方法 | 验证目的 |
|---|---|---|
| Z0 | 同裁剪、同通用医学提示的单图 Qwen | 区分架构与模型/预处理；历史 V03 另列 |
| R1 | 真实相似 2恶2良、多图、完整合法参考文字 | 主 CaseRAG 信号 |
| R2 | 从同一 R_f 随机取2恶2良、互异组件、真实图与真实文字 | 是否必须相似；不要挑选对真实臂有利的随机种子 |
| R3 | R1 的参考文字、标签、相似度全保留，参考图换同尺寸中性灰图；目标保持真实 | 图像是否带来超出文字/标签的增益，保持图数与尺寸 |
| R4 | R1 的四张参考图仍真实，参考图与整组良恶性/诊断/肤色文字错配，按固定交叉类 derangement；目标不变 | 是否依赖真实图文配对；仅离线负对照，不用于解释/部署 |
| K0 | 同特征库 top4 余弦核加权 kNN；`w=exp(10*sim)` | 纯检索是否已足够 |
| K1 | 同 R1 2恶2良相似度特征，例如恶/良相似度各两项、差值或核加权比例，训练侧 LR | 与 R1 信息来源匹配的强非 VLM 检索对照 |

如果资源足够，在核心锁后再做 R5=真实普通 top4、R6=参考文字但不提供参考图（不等 token 成本）、R7=R1 无诊断/肤色与相似度仅保留真实二分类标签。R4 若错配文本相似度难以严格解释，保留原位置的相似度、仅错配标签/诊断/肤色元组并写明；不得变为误标目标。R3 与 R4 是对照而非故意生成可用于临床的错误数据。

预检 G1：只用 R_f 或 C_f 非外折小样本（建议每折 6、共24），重复单图验证原 P9 对应 scorer；验证多图 grid 对齐、A/B 两向均有限、同请求复跑稳定（最大绝对差 <=1 或解释原精度误差）、真实图与灰图/错图差异、顺序交换相关系数 >=0.7（探索性，不能仅凭相关通过科学验收）、主样本可评分率目标100%、测试边界平局 <=20%席位。无法评分一律记录，不静默填 0/删除；主臂缺失可重试最多2次，仍缺则主协议阻塞，不用 fallback 凑结果。对外折所有臂失败仍保留槽位清单。不得在外折预检后改 prompt。

---

## 6. 融合与 DMY 镜像：分阶段，不混淆架构与基座变化

### 6.1 唯一主候选和强对照（必做）

固定数值风险 b=S04；以 `StandardScaler + LogisticRegression(C=1.0, max_iter>=2000, seed=20261213)` 在各折 C_f 阴性病例拟合，应用 H_f。保持 S04 的原始概率数值输入形式（和 `phase9_refs/select` 对齐），不要同时改成 logit；标准化后线性融合。校准集正负支持足够；参数完全在 C_f 拟合，保存均值、方差、权重、截距、来源。预测用 decision_function 排序，expit 概率供校准评价。C=1 为固定迁移配方，**不在外折选择 C 或模型**。

| 实验臂 | 风险排序 | 优先级 |
|---|---|---|
| T00 | 原 S04、S06、S_nonLLM、V03、V04、V05、V06、V07；其他旧臂按原样 | 历史锚点（不可重训覆盖） |
| T01 | 只用 b，经相同 C_f 单特征 LR | 同配方无 V，注意单调性和符号 |
| T02 | Z0 单信号；独立 Platt LR 只用于概率指标 | 同预处理单图 |
| T03 | R1 单信号；独立 Platt LR 只用于概率指标 | CaseRAG 本身 |
| T04 | b + Z0 | 严格同配方零样本对照 |
| **T05** | **b + R1** | **唯一预登记主候选** |
| T06 | b + R2 | 随机参考控制 |
| T07 | b + R3 | 参考文字/灰图控制 |
| T08 | b + R4 | 图文错配控制 |
| T09a/b | b + K0 / b + K1 | 同训练侧融合、强非 VLM |
| T10 | 原 S06 + R1、原 S06 + Z0 | 次要配方，不能替代主候选 |

S04+R1 的 LR 若学得负视觉系数，按预先定义将 T05 标记 `NEGATIVE_VISUAL_WEIGHT`，不要从外折结果选备用方案。可以额外报告 DMY 式正权标准化混合 `z_b + w*z_R1`，固定 w=0.75（不是照搬 DDI 学得权重宣称最优），或者仅用 C_f 的内部组分割选择 w∈{0.25,0.5,0.75,1}；固定为次要臂，主结论不改变。校准集可做训练侧诊断，不能宣称为独立验证。如果多次试验调整任何预登记配方，须在 H_f 揭盲前写新版本锁与原因；不得事后替换主臂。

### 6.2 DMY 训练侧数值堆叠镜像（次要，但应实现）

DMY 用两编码器 raw/TTA 四路 OOF logits、L2 网格 0.0005 到 1、训练池堆叠，而非原始单 F/M 风险头。为了不更换模型基线，构建**新增候选**，不修改/覆盖 F、D 或 S04/S06：

- `M00 = PAD_Numeric_Stack`：先采用原冻结 F/D calibrated probability 与 raw logits、S04/S06 或 M 概念（使用历史缺失指示和训练侧 ECDF；避免无意重复特征）做训练侧堆叠。预登记最简单的输入为 `[logit_F,logit_D,logit(S04),logit(S06)]`，概率 clip 固定 eps=1e-6；候选 `M00` 不是旧数值基线。用 `phase9_refs.py` 的组隔离深层 OOF 或同等严格 adapter 生成训练特征；训练 M00 在 R_f 的 OOF 阴性，C_f/ H_f 预测上游均需符合角色隔离。C 选择在 R_f 内层 grouped OOF，候选网格 `.0005,.001,.002,.005,.01,.05,.1,1`，以 logloss 为主、平局取较强正则；不可在 C_f/H_f 拟合 M00 权重后又用同数据假装独立评价。
- 若原 OOF 角色或成本不足以安全构建 M00，报告 `BLOCKED_STACK_ROLE`，不得使用会含验证组件标签的旧 OOF 盲拼。可用预定固定旧 S06 作为 DMY-style 数值输入的安全降级（T10），不得称为完整 stack。
- `M01`（资源充足才跑）：仿 DMY 原图、水平翻转、垂直翻转、中心90%裁剪的 embedding mean，新增 F_raw/F_TTA、D_raw/D_TTA 候选四路训练侧 LR（raw 可复用符合角色的原头；TTA 新头不替换 F 初筛），TTA 训练严格在 R_f，按标签×已知肤色加权只用于训练，未知单独记组、空组不造数据。按组嵌套 OOF 生成四路 logits，堆叠，另保留 MONET 原 S04/S06。预处理/变换和正则网格先锁。报告是否真正实现 DMY raw/TTA，而不是把 M00 误称完全等价。
- `M02 = M00 + R1`、`M03 = M00 + Z0`、`M04 = M00 + K1` 采用与 T05 同样的 C_f 融合。若 M01 完成，也配单图、无 V、CaseRAG 对照。所有新 stack 结果按配对次要臂评价，不能外折挑最优冒充唯一主方案。若 M02 显著改善而 T05 不改善，只标记独立的镜像候选待确认，明确改善来自联合改变，不能据此宣称 R1 在冻结 S04 上已验证。

---

## 7. FairCal、调用路由和解释（DMY 流程的其余部分）

### 7.1 肤色估计与公平性校准（有足够支持才执行）

PAD 历史 FIT V–VI 样本约 10、恶性极少，且未知组较多。实际按每外折训练/校准、初筛阴性统计支持，不沿用 DDI 的 12/34/56 配额。Fitzpatrick 标签不是照片颜色的直接真值；任何预测组只作为研究代理，禁止推断真实个人身份或声称医学公平性已证实。

- `F00`：在本地实现 DMY `peri_lesional_ita_stats`，用 Lab ITA 周缘统计作为**仅肤色估计器输入**，记录可用像素、未知。以 R_f 已知组标签训练 `VisionSkinToneEstimator`（归一化 F/D embedding + ITA，LR，分组 OOF；不向恶性分类器提供真实组或 ITA）；C_f/H_f 只用预测组及置信度。真实组只在训练监督及 evaluator 分层统计使用，不由模型自动补标作为真值。未知、低置信或不支持类别可退回 global offset=0，记录。
- `F01`：数值 S04 / M00 的群体校准。用 R_f 内部按组件交叉拟合且不接触 C_f/H_f 标签的 OOF 阴性良性 scores，q80_g-q80_global 得 Δ_num,g；若缺少这种安全 OOF，则标记数值先验不可用，不直接复用混入 C_f 标签的分数；每组训练侧良性至少 10 才可估，样本不足则 Δ=0 并标记 unsupported。校准样本 n_g<10 时不估独立 CaseRAG 偏移，或者用事先锁定的收缩式并显式报告低支持；本轮默认不估。偏移全在训练侧生成；同一可比 logit 空间运算，独立数值公平校准时，若 S04 是概率则固定 logit clip 转换再估偏移，原 S04 基线仍保持不变；联合融合的数值先验另按 T05 实际输入单位估计。
- `F02`：DMY 的经验贝叶斯式收缩。对于可支持组，C_f 良性 q80 估 Δ_rag,g，n_ben/(n_ben+20) 收缩，融合标准化 LR 将权重转换为原始输入空间有效系数 a,b，再 `Δ_fus,g=a*Δ_num,g+b*shrink*Δ_rag,g`（注意数值项须与 LR 实际输入单位一致；若主 T05 用 probability，Δ_num 必须用对应 probability 单位）。score'=score-Δ，未知/不支持不移位。报告 `T05 vs T05+FairCal` 和 `T01 vs T01+FairCal`，不把后者的改善归于 VLM。不得直接用真实目标 FIT、测试 ROC、全体外折标签拟合。
- 可选 VLM 三肤色 anchor 法只在训练/校准可支持时作为诊断，非主目标、非必须，不因它性能好而更换组定义。

FairCal 能改变跨组排序，不等价于视觉特征提升；要报告真实组 n/FN/捕获/复核负担、预测组混淆、Brier/AP、组内与组间效果。若某组 FN<5 或分母为0，只报告计数和不确定性，不报稳定公平性结论；深肤色支持不足是预期限制，`NOT_SUPPORTED` 不导致 H1/H2 失败。没有足够证据，不默认上线按肤色差异化的决策。

### 7.2 Selective routing（在全观察结果封存后，有限成本评估）

DMY 规则：`est_skin_tone==56 OR abs(p_num-0.5)<=q30_train`。先在 C_f/R_f 预计算相同规则的阈值，只用可获得的数值概率/预测组；若肤色不支持，使用不确定性规则单独标明。不得用 H_f 标签或全量 CaseRAG 输出决定是否调用。把 q30 解释成不确定性选择而非自动保证30%调用。

另做与历史 P0 比较的固定预算诊断：以 295 逻辑附加动作作为历史参照但不声称一个五图两次前向等价于一次 DINO/MONET；独立报告按实际 GPU/token/逻辑调用的成本。预先确定每折 VLM query 上限 floor(n_f/2)（74,75,80,66，共295），若 DMY 规则超过上限，先按训练侧锁定的触发优先顺序、再按 |p_num-.5| 和 hash 截断；对照用同数量的 top-K 边界附近选择和固定随机选择。未触发病例用同配方纯数值分数，**混合两个风险头前须在 C_f 做同一尺度的概率校准**，比较 Brier/AP 与队列稳定性。不得简单混合不可比较 raw logits。

在全量已缓存的情况下，按决策前确定 mask 的 offline replay 可以评估捕获，明确称为模拟/逻辑节省；实现真实 `--route-only` 路径，单测用 spy 验证只为触发病例发起推理，且未触发不读取 VLM 缓存。记录实际执行次数和缓存读写；只有真正 run 且成本独立计数才报告实测节省，不重复烧 GPU 只为验证模拟。若 T05 核心不支持，路由最多执行低成本诊断，不进行复杂 VOI 优化、不重开 P0。

### 7.3 结构化解释（后置，非主门槛）

借鉴 `grounded_brief_v2`，最多选择固定 12 个已入主方案 Top-K 的 opaque slots（每折按排名前3，排名 seal 后选择），本地生成 JSON：`visual_observations`, `supporting_cues`, `counter_cues`, `conflict_flag`, `reference_ids`（脱敏参考 ID）、`unknown_limitations`, `review_summary`。数值字段由程序注入/校验，不让 LLM 自己编造数值或诊断，目标真值不提供；参考标签可追溯到训练库。输出仅在私有环境，公开仅脱敏示例；无医学专家核验不能声称临床解释正确。解释前后全量排序 SHA256 完全一致。预算不足或模型无可靠 JSON 则记录 `NOT_EVALUATED`，不反复调 prompt。

---

## 8. 执行阶段、验收和修复（按顺序）

| Gate | 任务 | 验收 | 未通过时 |
|---|---|---|---|
| G0 | 分支审计、历史只读验证、环境、冻结数据角色、预算 | 原队列/哈希/1512/590/81/117/历史捕获一致；本地权重核对；可用 GPU | 先定位缺缓存、版本、分组或路径；只允许原配置复原；无法复现=BLOCKED |
| G1 | 多图 adapter、检索及对照单测、训练侧预检 | 正确图文对齐、角色零交叉、原单图兼容、A/B 合法、缓存隔离、4 refs 互异组件 | 最多两轮针对 processor/图像格式/token/显存等工程修复；不换模型，不看外折真值 |
| G2 | 锁 C_f、全量校准侧 Z0/R1/R2/R3/R4、K0/K1、融合头 | 每折有足够训练支持，校准 predictions/参数/refs 完整；负对照可生成 | 修泄漏和坏缓存；只允许训练侧固定的 C_f 备用角色；不以校准增益为借口跳过不利外折 |
| G3 | 外折全观察推理与评分（所有必做臂） | 590 slots/臂，四折 K 原样，零外折真值访问，成本完整；排序文件/主方案/代码 seal | 允许 OOM 减 batch、按固定 shard 续跑、两次重试；不减图数/分辨率/病例或换模型；缺失即阻塞，不部分算分冒充完整 |
| G4 | 独立 evaluator 一次揭盲，结果复算与机制审计 | 配对结果、AP/AUROC、CI、每折、增减病例；独立实现复算队列与指标 | 只修计算/报告 bug，保留旧值与勘误；禁止新训练/重选参/新 prompt |
| G5 | DMY 训练侧堆叠、公平性、路由与解释 | 按预注册条件完成或精确 NOT_SUPPORTED/NOT_EVALUATED；主排名不变 | 可行性不足即记录，不影响核心科学结论；不启新主方案 |
| G6 | 独立审核、历史回归、最终封存和迁移决议 | 所有必须产物齐，主结论与门槛机械一致，历史文件未变 | 补审计/文档，不增加科研试验；截止输出明确阻塞/未完状态 |

**注意 G5 的依赖时序**：任何拟在报告中评价外折标签的次要堆叠/FairCal/路由臂都必须在 G4 首次揭盲前锁定输入、参数、代码、队列（可与 G2/G3 并行）。揭盲后的 G5 只做已锁定结果复算、路由工程 spy、解释和报告，不据 G4 结果再拟合/换臂。资源不足则在揭盲前锁定 `NOT_EVALUATED`，不能补挑一个事后更优方案。程序拆 `prepare`/`fit`/`infer`/`seal`/`evaluate`，evaluate 独立读取标签，禁止 evaluate 反调训练。

---

## 9. 指标、主要迁移门槛与决策

### 9.1 报告指标（所有臂同总体）

主指标：`FN_capture@K = sum_f hits_f /81`（实际 captured count），precision@117，新增/丢失 FN、交集、复核席位更替、残余 FN、四折变化，K=10/15/20/25/30% 曲线（每折向下取整）。只代表人工复核机会，不代表医生真实纠错或临床疗效。

辅助指标：阴性池 fold-n 加权 AP/AUROC，Brier/logloss（只有真实概率校准或明确模型输出为概率才算）、唯一分值/最大同分/边界席位，A/B 交换相关与错配响应，真实组及预测组计数、成本（参考图数、逻辑观察、VLM 物理前向、cache、tokens、GPU 秒、wall、峰值显存）。全体1512 的 AUROC 若额外计算，须独立注明全体 cohort 及相应全体训练侧校准，不与阴性池 AUROC 混用，不重设原初筛阈值，不是本轮必要目标。

独立 evaluator 对相同已封存排名用折内组件成对 bootstrap >=2200（沿历史抽样、相同随机种子、重采同组件，不重复把随机 seeds 当独立样本；报告条件 CI，不重训的局限），计算 T05-T04、T05-S04、T05-V05、T05-两种 kNN、T05-各破坏对照、T03-T02 的捕获差与 AP/AUROC 差（数据允许则另作 K 曲线）。如 CI 无法定义则报告原因。复算两次并确认结果一致。保留所有负结果及 CI；不得将 bootstrap 胜率误称 p 值。

### 9.2 预先固定主方案，不再因外折结果换人

本轮唯一主方案 T05，另有原固定 S04 与历史 Phase 9 最好次要 V05 等参照。以下是本次建议的**开发迁移门槛**，不是历史 P9 的原封不动门槛；从历史最佳 47 再增加3个，避免只打败较弱旧基线。开始 G1 前写入 `PROTOCOL_LOCK.json`。所有比较为**固定同一 117 席**，额外多图成本另外披露。

**机制通过 H1（同时满足）**：

1. R1 单信号 T03 相对新同图单图 T02，捕获至少净增2，且 AP 不下降超过 .02；报告 AUROC 但不能替代捕获。
2. 主 T05 相对同配方单图 T04 净增 >=3；T05 分别超过随机参考 T06、灰参考 T07、错配 T08 和最佳预登记非 VLM kNN（T09a/b 的较高捕获）至少2个 FN。若仅比灰图好但不比随机好，只支持参考/上下文可能有益，不支持相似检索特异性；若只比无 V 好，不能归因 CaseRAG。
3. 技术完整，无数据/组件泄漏、无外折拟合或主臂缺失，真实配对与破坏对照有可审计差异；不强行把多图上下文效果说成已经证实医学推理机制。

**性能通过 H2（同时满足）**：

1. T05 捕获 **>=50/81 (61.73%)**；比历史 V05=47 至少+3，比原主 V04=46 至少+4，比 S04=44 至少+6，也超过 V00=41；相对同配方无 V T01 至少+3。若历史复算发现这些值不一致，G0 先阻塞修复，不能降低绝对门槛。
2. 对 S04 与同配方 T04，分别至少3/4折不下降、最差折最多损失1个 FN；报告相对 V05 各折变化，不以跨折平均掩盖崩溃。AP 相对 S04 和 T04 均不低超过 .02；报告相对 V04/V05 的 AP、Brier 与 AUROC，不要求所有次要指标同时胜出。
3. 全量新增/丢失病例和公平性安全警报有记录。若某支持充分组明显退化或成本超锁，不能无条件推荐部署；报告适用范围及可选路由能否缓解。FairCal 不支持小组并不使 H2 自动失败，但不能宣称公平性已改善。

**迁移决议**：

| 结论 | 机械判定 | 下一步 |
|---|---|---|
| `ADOPT_CORE_DEV` | H1/H2 通过，且 T05-S04、T05-T04 的条件95%捕获差区间下限均>0；无关键安全/工程阻塞 | 建议将 CaseRAG+监督融合定为后续开发主架构；先封存结果，待用户决定正式合并 |
| `ADOPT_CORE_DEV_WITH_UNCERTAINTY` | H1/H2 点估计全部通过，但任一相关 CI 跨零 | 建议在开发层面暂转新架构，明确尚无独立确认；不宣传统计显著或临床有效；用户决定是否采纳 |
| `PROMISING_NOT_READY` | 机制或整体仅部分通过、CI/跨折不稳，或次要镜像胜出但主失败 | 给出具体失败项/配对增减，保留候选，不自动迁移、不追加下一轮 |
| `KEEP_OLD` | 完整公平比较后没有实质机制/主性能改善，或明显退化 | 保留原 P0/冻结数值审计，不继续靠换模型/调提示词追分 |
| `BLOCKED` | 无法完成可信主比较，缺资产、角色、技术失败或时间预算耗尽 | 记录已做证据及最小解阻操作；不将未执行记为失败/零分 |

若 T05 未过而 T03 单独明显较好，或次要 M02 超过50：单列为可供用户决定的候选，不能偷偷替换 T05。若所有臂 AUROC 提升但 FN@K 未达门槛，H2 仍未通过。不要将 P0 低预算结果与本轮全量多图成本做等预算优越性宣称。

---

## 10. 资源、自动迭代、截止与风险防护

- 预算建议（本轮执行前由 Codex 写入锁）：首次有效启动 T0 起最多 **12h wall、32 GPU-hours、16,000 次新增 VLM A/B 单提示前向**（每病例每信号通常2次；预检、失败、重试均计入；缓存复用不计新增物理前向但记逻辑）。最多 2 轮工程修复（同一错误不反复盲试），不进行开放式科学调参。不得申请额外付费 API。记录 UTC 起止和分项预算。预留最后 45 分钟报告/复算；资源任一到限即停新实验，安全终止本阶段所属进程，保留可恢复 checkpoint。
- G0 先按实际 C_f slots 总数计算 `2 * (sum_cal_neg + 590) * 5`（Z0、R1–R4）+预检/重试，测多图实际 token 与显存；如果超过预算，不能通过抽掉外折病例缩减主实验。先不做 R5–R7/TTA/肤色 VLM/brief，优先核心。若仍无法完整运行，G0 明确 BLOCKED_RESOURCE；仅可交付有标记的训练侧诊断，不将子集当完整结果。禁止无授权扩大硬预算。
- 允许利用已有集群和 GPU，模型每 GPU 单副本、降低 batch 解决 OOM，合法多图 batch 顺序验证；分 shard 幂等续跑，保留 started/finished receipts、随机种子和真实物理时间。不要假定一定有4张卡，按现场资源决定。禁止杀掉用户其他作业、删除历史数据、覆盖老权重、把整个 repo 清理重构。
- 自动迭代权限：只允许 G0–G3 中的工程性修复、补齐缺失文件、兼容 processor、修复缓存/隔离/计数 bug，以及本说明书已锁定的训练侧模型选择。每次修改记 `iterations.md`：问题、证据、修改、受影响范围、测试和成本。首次外折揭盲后只准报告/计算错误勘误，不新增训练或推理实验。若无结果或门槛不达，不得擅自把目标改成整体 AUROC 或引入新模型、新数据、新 VLM、Phase 11。

---

## 11. 工程组织和产物清单

建议仅新增以下文件/目录（按实际项目组织适配，不改历史锁）：

```
src/skinguard/phase10_transfer/
  roles.py             # 白名单、组件、训练/评估隔离
  retrieval.py         # embedding、2m2b、随机/灰图/错配/kNN
  vlm.py               # 本地多图、A/B logits、cache、成本
  fusion.py            # C_f LR、训练侧 stack、calibration
  faircal.py           # 可行性、估计肤色与收缩
  routing.py           # 先 mask 后推理、同尺度风险
scripts/phase10_transfer.py       # prepare/preflight/fit/infer/seal/evaluate/report
scripts/verify_phase10_transfer.py # 独立复算、协议检查
tests/test_phase10_transfer*.py
.runtime/phase10_dmy_transfer/    # 私有模型输入、标签、原图、回执和队列
phase10_dmy_transfer/             # 可公开的脱敏报告、汇总、哈希
```

实际 CLI 可参考：

```bash
python scripts/phase10_transfer.py prepare
python scripts/phase10_transfer.py preflight
python scripts/phase10_transfer.py fit
python scripts/phase10_transfer.py infer
python scripts/phase10_transfer.py seal
python scripts/phase10_transfer.py evaluate
python scripts/phase10_transfer.py report
python scripts/verify_phase10_transfer.py
python -m pytest tests -q
```

每个阶段应有幂等执行、resume、明确非零错误码与可识别 gate 状态；禁止伪造命令成功。建议必需报告：

- `BRANCH_AUDIT.md`、`PROTOCOL_LOCK.json`（HEAD、代码hash、roles、模型、prompt、选择规则、门槛、预算、截止）、`GATE_REPORT.json`、`iterations.md`。
- `BASELINE_REPRODUCTION.json`、`ROLE_AUDIT.json`、`REFERENCE_MANIFEST.json`（公开仅摘要哈希，细表留私有）、`PREFLIGHT.json`、`SIGNAL_DIAGNOSTICS.csv`、`CALIBRATION_PARAMS.json`、`RANKING_SEAL.json`。
- `MAIN_COMPARISON.csv`、`FOLD_COMPARISON.csv`、`PAIRWISE.csv`、`K_CURVES.csv`、`COSTS.csv`、`RETRIEVAL_ABLATIONS.csv`、`STACK_COMPARISON.csv`、`SKIN_GROUP_SUMMARY.csv`、`ROUTING_COMPARISON.csv`。未运行的臂在清单明确 `NOT_EVALUATED/NOT_SUPPORTED/BLOCKED`，不填 0。
- 私有 per-case predictions/refs/新增丢失 FN、完整 prompt/receipts、成本日志、所有分组审计；公开报告不含可识别图像、病例真实 ID、敏感元数据或 API 密钥。
- `AGENT_REVIEW_PHASE10_TRANSFER.md`：最多先用一页给出主判定、核心方法、历史与新结果、CaseRAG 机制证据、迁移建议、失败/局限和成本；附关键表、差异图与统计区间。`FINAL_DECISION.json`（H1/H2 每条 pass/fail/blocked、判定枚举）；`FROZEN.json`、`verification.txt`、`regression.txt`。保留负结果并说明何时停止；记录旧 P0/P1 完整性，不修改任何历史报告。

建议画四张紧凑图：固定 K 捕获比较（主）、每折 delta、K 曲线、性能-成本图；另附机制消融与分组支持表。不要以 Web 页面美观代替科学结果。

**最终自审**：逐项检查两分支来源是否真正核对、旧模型/原数据/原阈值未变、所有候选仅使用各自允许的训练侧参考、同一病例跨外折的缓存键与角色隔离、所有外折队列锁后才揭盲、对照只变化所声明因素、主门槛不被更换、统计和成本不夸大、病例数据不外发；最后提供实际执行命令、通过/失败数量和可复现路径。用户只要求一次受控架构迁移验证，做完本轮即停，不自动合并、不推送、不启动下一轮。

---

## 附录 A：源代码链接（本说明书基于直接核查）

- 分支差异：https://github.com/shuimoniang/SkinGuard/compare/1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6...02a051db01ced0922d22e067aaba7b683a278298
- DMY 核心库：https://github.com/shuimoniang/SkinGuard/blob/02a051db01ced0922d22e067aaba7b683a278298/src/skinguard/vlm_audit.py
- DMY benchmark：https://github.com/shuimoniang/SkinGuard/blob/02a051db01ced0922d22e067aaba7b683a278298/scripts/phase10_ddi_benchmark.py
- DMY 设计：https://github.com/shuimoniang/SkinGuard/blob/02a051db01ced0922d22e067aaba7b683a278298/docs/PHASE10_MIRROR_DESIGN.md
- DMY 实测汇总：https://github.com/shuimoniang/SkinGuard/blob/02a051db01ced0922d22e067aaba7b683a278298/phase10/ddi_benchmark_summary.csv
- 我们 Phase 9 scorer：https://github.com/shuimoniang/SkinGuard/blob/1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6/scripts/phase9_gpu.py
- 我们 Phase 9 OOF/融合：https://github.com/shuimoniang/SkinGuard/blob/1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6/scripts/phase9_refs.py 和 https://github.com/shuimoniang/SkinGuard/blob/1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6/scripts/phase9_select.py
- 我们 Phase 9 最终报告：https://github.com/shuimoniang/SkinGuard/blob/1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6/phase9/Final_rescue/AGENT_REVIEW_PHASE9.md

说明：上述公开源码和报告已读取；此说明书不是已执行的 Phase 10 结果。私有模型权重、本地图片、原始回执、运行成本及资产可用性仍由 Codex 在授权环境的 G0 核查。本说明书中的12小时/32 GPU小时/16000前向与50/81门槛为本次新提出的预登记开发标准，非用户此前明确指定的配额，也非 DMY 原始阈值。
