# NeuroKGL

**知识图谱引导的临床与脑部 MRI 多模态认知状态分类**

[English](README.md) · [项目报告](docs/NeuroKGL.pdf) · [实验记录](docs/NeuroKGL_Experiments.pdf) · [复现说明](docs/REPRODUCE.md)

## 核心问题

两条课程基线漏判的 AD 受试者都被分到了 MCI。NeuroKGL 围绕相邻类别的区分，先根据临床表型选择脑区，再让分类器分别考察两路信号的一致和分歧。

![NeuroKGL 总体方案](assets/NeuroKGL.svg)

- **个体化脑区检索**。从 PrimeKG 中提取 509 条共同标注路径，结合语义相似度和节点连接度，压缩为 61 个有支持的表型与脑区组合。个人的表型强度决定最终区域权重。
- **跨模态交互**。保留区域加权信号、临床与影像的乘积和绝对差，分别学习 CN 与 MCI、MCI 与 AD 两条边界。
- **文献证据重排**。NeuroKGL-RAG 对有引文的路径进行离线评分。与仅用图结构相比，146 人的输入表征发生改变，最终分类保持一致。

## 实验结果

| 模型 | 准确率 | Macro-F1 | 宏平均 AUC | AD 召回率 |
|---|---:|---:|---:|---:|
| PrimeKGL | 79.81% | 76.92% | 90.70% | 61.03% |
| DemRKGL | 79.66% | 76.52% | 90.62% | 58.76% |
| 纯临床集成 | 82.50% | 81.06% | 94.07% | 77.73% |
| NeuroKGL-RAG | 82.50% | 81.04% | 94.01% | 77.32% |
| **NeuroKGL** | **82.69%** | **81.21%** | **94.03%** | **77.11%** |

在 535 人训练队列上，按人五折交叉验证，每个种子合并折外预测，再对五个种子取平均。与两条课程基线相比，97 名 AD 受试者中平均多识别 15.6 和 17.8 人，AD 召回率提升均通过 Holm 校正。MCI 召回率分别下降 2.70 和 2.57 个百分点。Macro-F1 的两项差异校正后未达显著，完整模型比纯临床集成高 0.147 个百分点。168 人预留测试集尚无成绩。

![五个种子下的 Macro-F1](assets/seed-stability.png)

## 本地复核

下载并解压仓库，在能看到 README.md 的目录打开终端。使用 Python 3.10 及以上版本直接运行以下命令，无需安装依赖或下载受试者数据。

```bash
python verify.py
```

合成数据演示和单元测试使用以下命令。

```bash
python -m pip install -r requirements.txt
python run.py --demo
python -m unittest discover -s tests -v
```

演示只用于检查程序。完整实验需要获授权的本地数据与模型权重。公开版仅提供汇总结果、公共路径和证据评分，不提供受试者记录、原始 MRI 或个人预测。

[横向比较](results/comparison.csv) · [模块消融](results/ablation.csv) · [临床字段删减](results/robustness.csv) · [配对统计](results/paired_tests.csv) · [算力记录](results/cost.csv)
