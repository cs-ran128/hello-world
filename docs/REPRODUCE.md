# 复现指南

本仓库的 `solutions/Bxx/student.py` 是平台实际提交版本。平台公开实验资源（`dataset.py`、`data/`、`local_train_basic.py` 等）可通过登录课程平台后从各题“资料”下载；它们未纳入本仓库。

## 1. 环境

```bash
conda create -n ai-sec python=3.12 -y
conda activate ai-sec
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

没有 NVIDIA GPU 时，可将训练命令的 `--device auto` 改为 `--device cpu` 或使用 CPU 版本 PyTorch。

## 2. 单题运行流程

以 B03 为例：

```bash
# 1) 从平台下载 B03 的“学生本地实验包.zip”并解压到工作目录
cd work/B03/
conda activate ai-sec

# 2) 放入本仓库的最终实现（或直接编辑 student.py）
cp /path/to/repo/solutions/B03/student.py .

# 3) 本地训练；测试准确率与产物写入 results/
python student.py --epochs 40 --seed 42

# 4) 按平台统一格式导出权重
python local_train_basic.py --problem B03 --out submission/model.pt
cp student.py submission/student.py
```

登录平台后，在对应题目页面粘贴/上传 `submission/student.py` 与 `submission/model.pt` 并提交评测。不要提交账号 token 或 Cookie。

### 各题训练与提交备注

| 题号 | 是否需上传权重 | 本地训练要点（最终提交所用配置） |
|---|---|---|
| B01 | 是 | 默认 100 epochs，Adam lr=0.01；`model.pth` |
| B02 | 否 | `python student.py`，数值/梯度对照 |
| B03 | 是 | 最终为 40 epochs；`model.pth` |
| B04 | 否 | `python student.py`；使用 COCO 预训练的 Faster R-CNN，首次需联网下载权重 |
| B05 | 是 | 基础实现训练 30 epochs；导出前将 `results/rnn_model.pth` 复制为 `results/model.pth`（`local_train_basic.py` 的 B05 入口寻找该文件名） |
| B06 | 是 | 默认 10 epochs；权重来自 `results/lstm_model.pth`，含字符表元数据 |
| B07 | 是 | 默认 20 epochs；随后可用 `training_extensions/optimize_b07_d.py` 做判别器后训练，导出 `models-v1` 含 `G`、`D` |
| B08 | 是 | 默认每策略 50 epochs，共 150 epochs；三个策略共六个权重 |
| B09 | 是 | 默认 2000 episodes；`results/q_table.npy` 导出为 `tensor-v1.q_table` |
| B10 | 是 | 基础实现默认 300 epochs 得 72.20 分；用 `training_extensions/optimize_b10.py` 从已有模型继续训练，选择验证集最佳 `dqn_improved.pt` 导出 |
| B11 | 是 | 默认 200 epochs；`gcn_model.pth` |
| B12 | 是 | 默认 10 epochs；完整 AG News 训练约需 20 分钟 GPU 时间；`transformer_encoder.pth` |
| B13 | 否 | `python student.py`，检查输出、注意力形状、行和等 |
| B14 | 是 | 默认 10 epochs，10k 测试准确率与 TensorBoard 日志；`mnist_cnn.pth` |
| B15 | 是 | 最终为 30 epochs；导出 `baseline` 与 `augmented` 两组权重 |
| B16 | 是 | 在参考脚本中补充保存 `LeNet.pth`、`AlexNetMini.pth`、`VGGNetMini.pth`，最终训练 20 epochs；仓库内代码已包含保存逻辑 |
| B17 | 是 | 2 epochs；`bert_classifier.pth`。首次需下载 `bert-base-uncased`，可设置 `HF_ENDPOINT=https://hf-mirror.com` 加速（视网络环境而定） |

> `local_train_basic.py --list` 会列出平台定义的导出格式。不同题目的权重文件名以该表为准。

## 3. 补充优化脚本

### 3.1 B10：继续训练 DQN

在 B10 的 `pkg` 目录内，已有基础权重 `results/dqn_model.pth` 时执行：

```bash
python optimize_b10.py
```

脚本使用 CPU 双线程、经验回放、Double DQN 目标与 Smooth-L1 损失；以 50 个验证种子的平均贪心回报选择最佳 checkpoint，保存为 `results/dqn_improved.pt`。验证最佳平均回报约 498.5/500。

### 3.2 B07：监督式后训练判别器

在 B07 的 `pkg` 目录内：

```bash
python optimize_b07_d.py
```

生成器保持冻结、照常产生假样本；仅用真实训练样本与生成样本对判别器做 12 轮平衡的 BCE 后训练，保存为 `results/discriminator_improved.pth`。随后将 `G`（原生成器）与改进 `D` 打包为 `models-v1` 导出并提交。

## 4. 核对官方成绩

`scores/platform_scores.json` 是从课程平台提交详情接口与排行榜接口取得的本人最终成绩快照。由于平台可能继续更新，复现时应以登录后平台页面为准。文件字段：

- `tasks[].score` / `tasks[].metrics`：每题最终得分与平台公开细分指标；
- `totalScore` / `rank` / `tasksCompleted`：排行榜总成绩、名次与完成数；
- `capturedAt` / `scoreReachedAt`：快照时间与达到该总分的时间。

作者成绩对应的账号仅由本人使用；仓库不包含任何登录凭据。
