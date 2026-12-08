# FMBD · 科研作品集

[English README](README.md)

FMBD 研究静息态 fMRI 的时间动态如何补充 T1 脑形态测量，用于阿尔茨海默病分期和轻度认知障碍（MCI）转归研究。项目把区域长记忆、定向预测耦合与多重分形特征拼为功能表征，再与 T1 特征融合，并用受试者级嵌套交叉验证评估。

读者可从 [方法导览](docs/METHOD.md) 进入核心源码，或在 Python 3.12 环境下运行：

```bash
python -m pip install -r requirements.txt
python -m examples.extract_synthetic_features
```

这会对一组生成的 6 区域时间序列实际提取 68 维特征。另有合成数据的端到端检查，覆盖折外预测、概率归一化和归因输出。[查看验证记录](docs/VALIDATION.md)

本作品集包含研究代码、虚构输入样例和软件测试。原始影像、参与者级衍生数据、论文正文、未公开实验结果与模型权重均不随仓库分发。[查看发布范围](DATA_NOTICE.md)
