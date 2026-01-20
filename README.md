# ML 图学习项目：MUSAE GitHub 社交网络

本项目实现一个面向图数据的端到端机器学习流程，覆盖数据准备、建模与分析。

## 1) 数据集准备

从 Kaggle 下载数据集，并将原始文件放到如下位置：

- `data/raw/musae_git_edges.csv`
- `data/raw/musae_git_target.csv`
- `data/raw/musae_git_features.csv`

## 2) 安装依赖

```bash
python -m pip install -r requirements.txt
```

## 3) 运行流水线

节点分类（基线）：

```bash
python scripts/run_pipeline.py
```

链接预测（主线）：

```bash
python scripts/run_link_prediction.py
```

node2vec + LR（主模型对比）：

```bash
python scripts/run_node2vec.py
```

常用参数：

- `--tag` 给本次结果加标签，避免覆盖
- `--embeddings-out` 保存 embedding（便于复用做边特征消融）
- `--reuse-embeddings` 读取已保存 embedding，跳过训练

node2vec 消融实验（可选）：

```bash
python scripts/run_node2vec_ablation.py
```

## 4) 输出结果

节点分类会在 `reports/` 目录下生成：

- `reports/eda.json` 图统计信息与标签分布
- `reports/degree_hist.png` 度分布直方图
- `reports/metrics.json` 模型指标
- `reports/confusion_matrix.png` 测试集混淆矩阵

链接预测会生成：

- `reports/linkpred_baselines.json` 启发式基线指标（CN/AA/Jaccard/PA）
- `reports/linkpred_metrics.json` 结构特征 + LR 指标
- `splits/train_pos.csv` / `splits/train_neg.csv` 训练集正负边
- `splits/val_pos.csv` / `splits/val_neg.csv` 验证集正负边
- `splits/test_pos.csv` / `splits/test_neg.csv` 测试集正负边

node2vec 会生成：

- `reports/node2vec_metrics.json` node2vec + LR 指标
- `reports/node2vec_runs.csv` 逐次运行汇总表

消融实验会生成：

- `reports/ablation_raw.csv` 逐次运行结果
- `reports/ablation_summary.csv` 各配置均值与标准差

## 5) 说明

- 若缺失原始特征，流程仍可使用结构特征（度、聚类系数、PageRank）运行。
- 可通过命令行参数调整划分比例与随机种子，见 `--help`。
