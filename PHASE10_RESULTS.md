# SkinGuard Phase 10 · DMY 迁移验证

**PROMISING_NOT_READY**。固定 117 个复核席位时，主候选 T05 捕获 47/81 个原始漏诊，与历史 V05 持平。次要单图堆叠 M03 捕获 50/81。两项主门槛均未通过，保留原流程。

- [完整审查报告和比较图](phase10_dmy_transfer/AGENT_REVIEW_PHASE10_TRANSFER.md)
- [主结果](phase10_dmy_transfer/MAIN_COMPARISON.csv) · [配对区间](phase10_dmy_transfer/PAIRWISE.csv) · [判定明细](phase10_dmy_transfer/FINAL_DECISION.json)
- [分支审计](phase10_dmy_transfer/BRANCH_AUDIT.md) · [实施规范](SkinGuard_Phase10_DMY_Transfer_Implementation.md) · [复算记录](phase10_dmy_transfer/verification.txt)

本分支发布已封存的开发集实验。实验基线为 1d8e152，DMY 对照固定为 02a051d。发布后的分支状态与审计文档记录的实验时状态不同。病例、模型和私有回执仅保留在授权机器上。

在仓库根目录执行 `python3 scripts/verify_transfer_release.py` 校验公开文件。授权机器可追加 `--private` 检查私有清单。[原复现说明](phase10_dmy_transfer/REPRODUCTION.md) 中的 phase10_freeze.py 要求 HEAD 仍为实验基线，发布提交后请改用上述校验命令。不要重跑训练或推理。
