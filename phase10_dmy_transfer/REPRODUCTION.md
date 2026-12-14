# 离线复核

在原授权机器的 project/ 目录执行。历史资产、派生图、模型和私有日志均不可外发。禁止 Python -O。先验证 FROZEN.json，完整重算只使用下列命令。两轮复算采用独立 AP/AUROC 实现，主评价和补充表均按已有文件逐字比较。

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=.runtime/clean-cpu-venv/bin/python
for v in verify_phase6 verify_phase7_p1 verify_phase8 verify_phase9; do "$p" -B scripts/$v.py || exit 1; done
"$p" -B scripts/phase6_regression.py
"$p" -B scripts/phase10_transfer_evaluate.py
"$p" -B scripts/phase10_supplement.py
"$p" -B scripts/verify_phase10_transfer.py
"$p" -B scripts/phase10_freeze.py verify
```

## 已执行路径

以下为生产顺序留档，已揭盲，不得重新运行训练及推理。CPU 入口均使用上述 p 加 -B。GPU 入口使用 ~/miniconda3/envs/vlm/bin/python -B、CUDA_VISIBLE_DEVICES=0,5、OMP_NUM_THREADS=2、HF_HUB_DISABLE_TELEMETRY=1 和上述离线变量。单进程分片 BF16，计双卡时间。两次方向为一批。私有回执及工作日志位于 .runtime/phase10_dmy_transfer/。

1. 读取 git show 02a051d 与 HEAD，核对 55 个 blob。verify_phase9.py。scripts/phase10_transfer_roles.py，phase10_transfer_assets.py，phase10_transfer_retrieve.py。首次清单读取过早，待编码完成后原样复核。PROTOCOL_LOCK.json 在 G1 前封存。
2. phase10_transfer_gpu.py preflight，phase10_transfer_preflight.py。phase10_transfer_stack.py，phase10_transfer_tone.py，phase10_transfer_tta.py（CPU 六线程）。phase10_transfer_gpu.py cal，phase10_transfer_receipts.py cal，phase10_transfer_fit.py，phase10_transfer_seal.py lock。路由仅模拟，不另烧 GPU 执行 --route-only。
3. phase10_transfer_gpu.py held，phase10_transfer_receipts.py held，phase10_transfer_seal.py seal。COSTS 和 WORKER_COSTS 是当时核心快照。phase10_optional.py 依次 register、cal、fit、held、seal。phase10_brief.py 在揭盲前完成。ALL_SIGNAL_COSTS、ALL_WORKERS 与 BUDGET 为合并账本。实际 A/B 缓存命中为零，无物理重试。
4. 上述两个评价入口和独立验证器重复两遍。phase10_report.py 汇总判定与图，最终只读回归、文件核验和封存。主分析 67 臂，附加 3 臂独立表。私有未通过格式校验的解释不可用。
