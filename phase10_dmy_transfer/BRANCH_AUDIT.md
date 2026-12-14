# G0 分支审计

基线 skinguard-phase4 1d8e152bb9103b1012d08ed7753dcfe2e9dfe2f6 也是 merge-base。dmy-organize 固定 02a051db01ced0922d22e067aaba7b683a278298，新增 2593d78、6e2d573、02a051d。同步所得分支尖端 8f416c5 的后续工作排除。source_index.txt 记录两侧 55 个文件的 blob、字节数与函数行号，HEAD 指基线。仅在原树新增隔离路径，未合并。根目录规范从 phase10/ 同名文件复制。

## 接口与差异

DMY scripts/phase10_ddi_benchmark.py:64–265 在 DDI 上使用 ViT、ResNet、TTA、加权分类头和堆叠。其汇总 90 个测试样本中恶性 23，Numeric_Stack、VLM_CaseRAG、Fusion_Num_VLM 的 AUROC 分别 0.7664、0.7823、0.8352。其 580 行特异度工作点不能用于 PAD 固定队列。238–265 行双路归一化拼接与近邻投票迁移到冻结 F/D 原向量，313 行分标签检索改为组件互异 M1 B1 M2 B2。462–561 行 cal45 融合与负权回退不直接复制，按本轮 C_f 预注册配方执行。562 行偏移只作有支持的次分析，721 行解释仅限封存后。

DMY src/skinguard/vlm_audit.py:175 从 API top logprobs 处理 A/B，368–410 行交错参考文本和图片再放目标，交换答案方向。PAD 参考诊断不保证活检，须单列确认状态。禁用 llm_client 与外部请求。沿用 scripts/phase9_gpu.py:58 本地最后位置 logits，新增多图顺序和缓存隔离验证。旧单图回执不能代替新对照。

## 角色和历史证据

phase7_roles.split 从 Phase 4 risk_oof 取训练标签，按 cluster 排除 outer_hold。phase9_refs.build 每个 Phase 6 inner 子折对 risk_oof 阴性拟合，predict 只接受训练标签，outer_hold 阴性 val 在不交叠断言后写入 outer_train。取对应 val 校准，参考库限其训练侧，外折复用 Phase 7 base。C 与 H 上游拟合规模不同，禁止用 H 校正。

项目 .runtime/clean-cpu-venv/bin/python -B scripts/verify_phase9.py 在 PYTHONPATH=src 下退出 0。复核 1512 图、590 I2、3172 历史序列、64 深层划分、16 内池、40 队列、2200 组件抽样和 39 份封存文件。历史运行日志见私有 history_cpu.log。首次尝试的 vlm 环境缺 sklearn，未运行到验证逻辑。

verify_phase9.py:144–159 按分数和冻结 tie-break 重建队列、核验捕获集合，196 行逐文件核对 Qwen 权重。V00/V01(S04)/V03/V04/V05 捕获分别 41/44/46/46/47。phase10_transfer_roles.py 两次执行一致，核对全部 16 个内折的 valid 与 train 对应项和 4 个外折的 base 逐项分数。首选 inner0 均满足，校准阴性 104/82/85/85，含阳性 12/10/9/9。核心前向 9460，另有 6540 次额度供预检、重试及符合条件的次分析，仍受实际时间限制。

vision.get_embeddings 在两路分别校验 artifact_version，原缓存各 1891 条，取 1512 个开发槽，维数 1280/384。data.py:155–184 按原始文件哈希最小值选择病灶图，多视图参与分组。phase2_audit.py:118 对 dHash 距离 1–4 统计，1–2 列入筛查。本轮任何视图距离不超过 4 均排除为配对。R4 交换相邻位置的标签、诊断、肤色和活检状态，保留图像位置的相似度。K1 采用 M1 B1 M2 B2 四个相似度。K0 使用相同限制下的前四个邻居，按 exp(10 sim) 加权取恶性比例。

## 训练侧镜像

M00 使用四列 F、D 原 logit 及 S04/S06 裁剪概率的 logit。外层训练行来自 phase9_refs.build 的内层 train 及 Phase 6 risk_oof。选择正则时按原四组留一，验证列沿用该组原 OOF；调参训练列从对应 deep 文件重建，再对每个特征验证组剔除整个组件，调用 phase4_nested.train_and_score 生成更深四折数值输入，再用 phase9_refs.predict 训练 S04/S06。缺少的合格 MONET 输入仅用冻结本地模型补算到私有 stack_monet。四折平均 logloss 决定正则，平局取较小 C。STACK_FIT 记录 16 次检查及训练特征摘要。

F00 复用原 512 JPEG，以 sRGB 转 D65 Lab 计算周边 ITA，使用与 DMY 相同边缘、中心、亮度和有效比例过滤。双路归一向量加 ITA/50 仅供肤色代理，未知 ITA 输入零，预测回退 unknown。固定 LR C=.05，最高概率低于 .5 回退 unknown。R 采用组件隔离 OOF，C/H 只用 R 模型。56 组每折训练标签总数已少于 10，禁用该组偏移。F02 要求数值和视觉两侧均达良性支持，否则联合偏移为零。

## 执行位置与补充差异

§1.1 的工作树条件优先于 §0 的分支建议。原工作树有未跟踪的 phase10/ 说明书，未收到独立工作树授权，故保持 skinguard-phase4 冻结 HEAD，在新增目录和脚本中隔离交付。无提交、合并或推送。DMY 的 CLEANUP_PHASE10 删除及归档计划不适用于历史锁。round2_diagnostics 记录临床提示打开、VLM 肤色关闭、A/B 交换相关 .7737，cal45_diagnostics 中两个 TTA 头的 C 分别为 .001 和 .002；本轮不套用这些值。M01 用冻结原始 F/D 与原图、横翻、纵翻、中心 90% 四视图均值，训练权重按标签与肤色记录交叉逆频，未知单组。M00 深层训练另补 62 份私有 MONET 缓存记录。R5–R7 在核心队列哈希固定后单列封存。
