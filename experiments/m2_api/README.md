# M2 四维与七维融合实验

[实验结果和局限](results/汇报.md) · [前一批实验与环境](../m2/README.md)

本目录保存正式使用 gpt-6-luna 的实验增量。weights.csv 与 calibration.csv 分别记录折内融合参数和 P0 校准参数。P1、P2 各自学习第四列的权重。P2 的原后三列移至第五至第七列。

将本目录复制到 dmy_final/m2_api。运行前需准备同级 m2 的 protocol.py、inputs.json、numeric.csv、optical.json、bio 特征及原工程运行环境。无需加载本地语言模型。病例级输入、回执、API 配置及运行日志均不随仓库发布。

从 dmy_final 执行以下离线检查。测试脚本仅用临时模拟分数验证路由，结果不会进入正式实验。

```bash
source activate.sh
python m2_api/prepare.py
bash m2_api/test_routes.sh
```

有完整私有回执时可直接运行 build.py 和 check.py，详见报告。执行 bash m2_api/run.sh 会将缺失请求的五张图片与提示发往第三方服务，可能产生费用。运行前须确认数据传输权限并在本地配置 ../api/api。正式采集使用的模型编码行上一行为端点，下一行为密钥标题，再下一行为密钥值。
