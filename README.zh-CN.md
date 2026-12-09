# FMBD · 科研作品集

[English README](README.md)

FMBD 研究静息态 fMRI 的时间动态如何补充 T1 脑形态测量，用于阿尔茨海默病分期和轻度认知障碍（MCI）转归研究。项目把区域长记忆、定向预测耦合与多重分形特征拼为功能表征，再与 T1 特征融合，并用受试者级嵌套交叉验证评估。

读者可从 [方法导览](docs/METHOD.md) 进入核心源码，或在 Python 3.12 环境下运行：

```bash
python -m pip install -r requirements.txt
python -m examples.extract_synthetic_features
```

这会对一组生成的 6 区域时间序列提取 68 维特征。运行 `python scripts/run_submission_smoke_test.py --extract-features` 可从 18 个合成参与者的 ROI 信号提取特征，再跑嵌套评估并检查折外预测、概率归一化和归因输出。合成演示用于验证软件流程。[查看验证记录](docs/VALIDATION.md)

**已公开**的部分包括 FMBD 特征提取、常规基线、T1 融合、折外评估和归因。运行入口从已预处理的 ROI 时间序列和配对 T1 表开始。

**未公开**的部分包括依赖授权数据和本地设施的 ADNI 采集、受试者与访视匹配、MRI 预处理及队列质控脚本，以及受试者级数据、队列与划分清单、模型权重和未公开结果。学习型对照模型的训练或适配流程也未发布，当前评估入口可接收另行准备的数值嵌入。[查看发布范围](README.md#release-scope-and-reproducibility)
