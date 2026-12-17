# AI 安全教学实验平台 · 人工智能基础课程开源报告

> **《人工智能基础》课程实战网站作业**：在 [AI-SEC｜AI安全教学实验平台](https://www.rgznaq.com) 完成基础题库，并开源提交代码、评测结果与实验报告。

![17/17 completed](https://img.shields.io/badge/basic_tasks-17%2F17-2a9d8f)
![score](https://img.shields.io/badge/total_score-1500.43%2F1700-2a9d8f)
![rank](https://img.shields.io/badge/leaderboard_rank-8%2F30-264653)
![license](https://img.shields.io/badge/license-MIT-blue)

## 结果速览

本仓库是课程作业的公开版本，包含 **17 道基础题** 的最终提交源码、平台成绩快照、训练补充脚本与完整开源报告。

| 指标 | 结果 |
|---|---:|
| 完成题目 | **17 / 17** |
| 平台总分 | **1500.4308 / 1700** |
| 平均分 | **88.26** |
| 排行榜 | **第 8 名**（达到时间：2026-12-17 21:47 UTC+8；快照采集：21:52 UTC+8） |
| 满分题数 | **5 题**（B01、B02、B04、B09、B13） |
| 90 分及以上 | **13 题** |

> 成绩以课程平台为准。原始结构化快照见 [`scores/platform_scores.json`](scores/platform_scores.json)。

![最终成绩分布图](docs/images/score-overview.png)

## 题目与成绩

| 题号 | 主题 | 实现 / 实验要点 | 最终得分 |
|---|---|---|---:|
| B01 | 前馈神经网络实现 | 4→16→8→3 MLP；ReLU、CrossEntropy、Adam | **100.00** |
| B02 | 激活函数对比可视化 | Sigmoid / Tanh / ReLU / LeakyReLU 函数值与解析梯度对照 | **100.00** |
| B03 | LeNet 手写数字识别 | 经典 LeNet 卷积网络；延长训练后提升泛化 | **97.30** |
| B04 | 预训练目标检测模型推理 | Faster R-CNN ResNet50-FPN v2；推理与阈值过滤一致性 | **100.00** |
| B05 | 基础 RNN 实现 | 序列二分类；RNN + 全连接分类头 | **93.55** |
| B06 | LSTM 文本生成 | 字符级 Embedding–LSTM–Linear；下一字符准确率 | **51.79** |
| B07 | DCGAN 图像生成 | 转置卷积生成器 / 卷积判别器；生成质量与多样性 | **51.63** |
| B08 | GAN 训练稳定性对比 | Vanilla / Label Smoothing / Gradient Penalty | **46.17** |
| B09 | Q-Learning 走迷宫 | 表格 Q-Learning；贪心路径与 BFS 最短路对照 | **100.00** |
| B10 | DQN CartPole | Double DQN 目标、Huber 损失与继续训练 | **99.25** |
| B11 | GCN 节点分类 | 两层 GCN：1433→16→7；Cora 图数据 | **86.74** |
| B12 | Transformer 编码器 | 词嵌入、位置编码、多头自注意力、AG News 分类 | **90.45** |
| B13 | 多头注意力可视化 | Q/K/V、缩放点积、掩码、多头与注意力热力图 | **100.00** |
| B14 | PyTorch 训练流程与 TensorBoard | CNN 训练管线、模型存取、TensorBoard 日志 | **98.87** |
| B15 | 数据增强对比 | 原始训练 vs. 随机仿射增强的 LeNet 对照 | **96.925** |
| B16 | 经典 CNN 图像分类架构对比 | LeNet / AlexNetMini / VGGNetMini 同条件比较 | **97.72** |
| B17 | 预训练 BERT 微调 | `bert-base-uncased` + 分类头；AG News 微调 | **90.04** |

## 仓库内容

```text
ai_security_foundations_lab/
├── README.md                       # 项目入口与成绩速览
├── REPORT.md                       # 开源报告全文（背景、方法、结果、讨论、复现、伦理）
├── LICENSE                         # MIT License（原创部分）
├── NOTICE.md                       # 第三方资料与学术诚信说明
├── requirements.txt                # 主要运行依赖
├── scores/
│   └── platform_scores.json        # 最终平台成绩、指标与排名快照（仅本人）
├── solutions/
│   ├── B01/student.py
│   ├── ...
│   └── B17/student.py              # 平台实际提交的完整学生实现
├── training_extensions/
│   ├── optimize_b07_d.py           # 冻结生成器后继续训练判别器
│   └── optimize_b10.py             # B10 的 Double DQN + Huber 继续训练
└── docs/
    ├── REPRODUCE.md                # 环境、训练、导出与提交说明
    └── images/                     # 成绩图与代表性实验图
```

### 代表性实验图

| B07：DCGAN 生成的 MNIST 风格数字 | B09：Q-Learning 贪心路径 |
|---|---|
| ![B07 generated digits](docs/images/b07-generated-digits.png) | ![B09 maze solution](docs/images/b09-maze-solution.png) |

## 快速开始

1. 阅读 [`REPORT.md`](REPORT.md) 了解完整实验设计与结果分析。
2. 各题最终提交源码位于 [`solutions/`](solutions/)；每个文件保留题目的类、函数、形状、属性名与输出约定。
3. 按 [`docs/REPRODUCE.md`](docs/REPRODUCE.md) 配置环境、从课程平台获取本题公开实验资源，完成本地训练后导出 `model.pt`，并在平台提交评测。
4. 可用以下命令核对成绩快照：

```bash
python -c "import json; d=json.load(open('scores/platform_scores.json',encoding='utf-8')); print(d['totalScore'], d['rank'], len(d['tasks'])); print([(t['id'], round(t['score'],3)) for t in d['tasks']])"
```

## 开源范围与说明

- **包含**：17 题最终提交的 Python 源码、官方平台成绩快照、报告、训练补充脚本、图表。
- **不包含**：登录 token、Cookie、个人手机号/学号、课程私有数据包，以及大体积模型权重。
- **权重说明**：平台采用“**本地训练、只上传代码和权重、服务器纯推理**”的模式。权重体积较大（其中 B17 约 438 MB，超过 GitHub 单文件 100 MB 限制），因此没有纳入 Git 历史；`solutions/` 保留生成权重的代码，[`docs/REPRODUCE.md`](docs/REPRODUCE.md) 给出导出命令。
- **成绩说明**：排行榜快照只记录本人成绩，没有抓取或公开其他同学的个人信息。
- **学术诚信**：实现依据课程平台公开提供的题目模板、资源与公开题解资料完成，并在 [`NOTICE.md`](NOTICE.md) 与报告“致谢”中如实说明；本仓库不包含隐藏测试数据、评测密钥或对真实系统的未授权攻击。

## 许可

原创报告、成绩图与补充脚本采用 **MIT License**。课程平台模板、题目描述、公开题解、数据集与预训练模型的权利归各自权利人所有；详见 [`LICENSE`](LICENSE) 与 [`NOTICE.md`](NOTICE.md)。

---

**作者**：陈昕冉（GitHub: [@cs-ran128](https://github.com/cs-ran128)） · 北京理工大学 · 人工智能基础课程作业
