# 基于 YOLOv8m 实例分割的 PCB 自动缺陷检测

《机器学习与深度学习》课程设计复现代码。本项目基于课程实验操作手册 v3「案例 8：PCB 自动缺陷检测」进行自主复现，加载预训练 `yolov8m-pcb-defect-segmentation` 权重完成 COCO→YOLO 分割格式转换、单张与批量推理、置信度/NMS IoU 阈值对照、官方 Box/Mask 指标评价及误检漏检归因分析。

> 说明：案例 8 基础层按教学要求**只加载预训练权重 `best.pt` 做推理与评价，不重新训练主模型**，因此主模型不含训练损失曲线；课程设计报告第四节记录的是实际推理与评价参数。仓库另附一条补充的 `YOLOv8n-seg` **真实模型基线对照实验**（`scripts/train_baseline.py`），仅在同一训练集上训练 30 轮用于模型规模对比，不改变基础层设定。

## 1. 运行环境

| 项目 | 版本 / 型号 |
| --- | --- |
| 操作系统 | Windows |
| Python | 3.11.17 |
| PyTorch | 2.8.0+cu128（CUDA 可用） |
| Ultralytics | 8.4.152 |
| JupyterLab | 4.6.3 |
| GPU | NVIDIA RTX 5060 Ti |

## 2. 目录结构

```text
.
├── notebooks/
│   └── 案例8.ipynb                 # 已清除大体积输出的干净代码版（22 个单元格）
├── scripts/
│   ├── summarize_metrics.py        # 自编指标汇总脚本（纯标准库）
│   ├── threshold_sweep.py          # 自编全测试集阈值扫描与默认参数基线对比脚本
│   ├── class_error_stats.py        # 自编分类别 GT/TP/FP/FN 统计脚本
│   └── train_baseline.py           # 自编 YOLOv8n-seg 真实模型基线训练与评测脚本
├── config/
│   └── data.yaml                   # 数据集路径与 4 类缺陷名称配置
├── results/
│   ├── official_metrics.csv        # 官方 Box/Mask 指标
│   ├── threshold_comparison.csv    # 单张样例置信度与 NMS IoU 阈值对照
│   ├── threshold_sweep_full.csv    # 全 36 张测试集阈值扫描（20 组，含 P/R/F1）
│   ├── error_summary.csv           # 逐图 GT/Pred/匹配/FP/FN 与平均 IoU
│   ├── batch_predictions.csv       # 批量预测明细（含类别与置信度）
│   ├── class_error_stats.csv       # 主模型分类别 GT/TP/FP/FN 与 P/R/F1
│   ├── baseline_metrics.csv        # YOLOv8n-seg 基线官方指标
│   ├── baseline_class_stats.csv    # YOLOv8n-seg 基线分类别 GT/TP/FP/FN
│   ├── baseline_train_results.csv  # YOLOv8n-seg 30 轮逐轮训练/验证 loss、mAP、lr 原始日志
│   ├── baseline_train_args.yaml    # YOLOv8n-seg 训练超参快照（Ultralytics args.yaml 原样）
│   ├── run_summary.json            # 运行摘要
│   └── run_summary_notebook.json   # Notebook 输出摘要
└── screenshots/                    # 14 张本机实机截图（环境界面 + 结果可视化）
```

**不包含**：课程部署包（约 32 GB）、`best.pt` 预训练权重、原始图像与标注数据集。这些文件由课程统一分发，请按 `config/data.yaml` 与 Notebook 第 2 个代码单元 `PORTABLE_PATH_SETUP` 中的路径指向本机部署目录，避免把大文件提交到 Git。

## 3. 复现步骤

1. 解压课程环境包 `实验环境部署.zip`，得到 `D:\cadreasoner_env_v2`（Python 环境）与 `D:\cadreasoner_package\cadreasoner_package`（部署包与 Notebook）。
2. 启动 JupyterLab：
   ```bash
   cd /d D:\cadreasoner_package\cadreasoner_package
   D:\cadreasoner_env_v2\python.exe -m jupyterlab
   ```
3. 打开 `notebooks/案例8.ipynb`，确认内核为 `Python 3 (ipykernel)`，按单元格顺序运行（含：COCO→YOLO 分割格式转换、人工标注可视化、权重加载、单张推理、批量预测、后处理阈值对照、官方评价、几何 IoU 与错误样本分析、摘要保存）。
4. 将生成的 6 个结果文件复制到 `results/` 后，运行自编汇总脚本：
   ```bash
   python scripts/summarize_metrics.py --dir results
   ```
   或在仓库根目录直接运行 `python scripts/summarize_metrics.py` 输出 Markdown 指标表。
5. （可选）全测试集阈值扫描与基线对比，输出 `results/threshold_sweep_full.csv` 与实例数-阈值曲线：
   ```bash
   D://cadreasoner_env_v2//python.exe scripts/threshold_sweep.py \
     --project-root D:/cadreasoner_package/cadreasoner_package \
     --weights D:/cadreasoner_package/cadreasoner_package/CADReasoner/third_party/pcb_open_source/yolov8m-pcb-defect-segmentation/best.pt \
     --out-csv results/threshold_sweep_full.csv \
     --out-png screenshots/案例8_任务7_全测试集阈值扫描.png
   ```
6. 分类别 GT/TP/FP/FN 统计（生成 `results/class_error_stats.csv`）：
   ```bash
   D:/cadreasoner_env_v2/python.exe scripts/class_error_stats.py \
     --project-root D:/cadreasoner_package/cadreasoner_package \
     --pred-csv results/batch_predictions.csv \
     --out-csv results/class_error_stats.csv
   ```
7. （可选）YOLOv8n-seg 真实模型基线训练与评测（生成 `results/baseline_metrics.csv`、`results/baseline_class_stats.csv` 以及 `results/runs/baseline_yolov8n_seg/` 下的逐轮日志与权重，约 8 分钟）：
   ```bash
   D:/cadreasoner_env_v2/python.exe scripts/train_baseline.py \
     --project-root D:/cadreasoner_package/cadreasoner_package \
     --out-dir results
   ```
   训练过程复核：仓库中 `results/baseline_train_results.csv` 为 Ultralytics 实际生成的 30 行逐轮日志（累计 472.398 s，train/val 四项损失、Box/Mask P/R/mAP、三组学习率），`results/baseline_train_args.yaml` 为同次运行的超参快照（`epochs: 30`、`seed: 20260922`、`batch: 8`、`imgsz: 640`、`split: val` 选模）；30 轮末轮验证指标与 `baseline_metrics.csv` 所载 best checkpoint 一致。大体积权重 `*.pt` 按 `.gitignore` 不入库，可用上述命令复跑生成。

## 4. 实测结果

36 张测试图像、79 个标注实例、84 个预测实例。

| 指标 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: |
| Box | 0.8262 | 0.3003 | 0.3284 | 0.2571 |
| Mask | 0.8262 | 0.3003 | 0.3298 | 0.2384 |

- 成功匹配 42 个实例，平均 Box IoU 0.8645、平均 Mask IoU 0.8477；误检 FP = 42，漏检 FN = 37。
- 阈值对照（单张样例）：`conf` 0.15/0.35/0.60 → 3/3/3 个；`nms_iou` 0.30/0.50/0.70 → 3/3/4 个。
- 全测试集阈值扫描（36 张）：基线 `conf=0.25, iou=0.50` 得 84 个预测、P=0.5000、R=0.5316、F1=0.5153（与表 4 一致）；`conf` 0.10→0.80 时实例数 143→23、FP 97→4、FN 33→60，`conf=0.40` 达最优 F1=0.5821；`nms_iou` 0.10→0.90 时实例数 81→152、FP 39→110、TP/FN 不变。
- 预测类别分布：安装错误 54、干焊 17、短路 13；平均置信度 0.5894（`pcb_damage` 类本轮无预测）。
- 分类别统计（`results/class_error_stats.csv`，conf=0.25 / iou=0.50）：`dry_joint` GT 18 / TP 6 / FP 11 / FN 12；`incorrect_installation` GT 42 / TP 33 / FP 21 / FN 9；`pcb_damage` **GT 5** / 预测 0 / TP 0 / FP 0 / FN 5（测试集确有 5 个板面损伤标注实例，零检出为完全漏检而非类别缺失）；`short_circuit` GT 14 / TP 3 / FP 10 / FN 11。
- 真实模型基线（`results/baseline_metrics.csv`、YOLOv8n-seg，COCO 主干迁移 + 同训练集 30 轮，3,258,844 参数 / 11.3 GFLOPs）：Box P/R=0.7088/0.3064、mAP@0.5=0.3355、mAP@0.5:0.95=0.2688；Mask P/R=0.7088/0.3064、mAP@0.5=0.3256、mAP@0.5:0.95=0.2327；默认阈值 79 个预测、TP=42、FP=37、FN=37、P/R/F1=0.5316。轻量基线与主模型在 Box mAP 上相当、默认阈值 F1 略高，且同样对 `pcb_damage` 的 5 个 GT 零检出，说明小样本下瓶颈在数据与弱特征目标而非模型容量。

## 5. 截图索引

`screenshots/` 下文件均来自本机实机运行，命名格式为 `案例号_任务号_内容.png`：

- `案例8_环境_JupyterLab启动.png`、`案例8_环境_内核确认.png`：环境搭建与内核确认（报告图 2、图 3）
- `案例8_任务3_人工标注可视化.png`：测试样本与人工分割轮廓（报告图 4）
- `案例8_任务5_单张实例分割预测.png`、`案例8_任务5_单张预测保存图.png`：单张推理结果（报告图 5）
- `案例8_任务7_置信度阈值对比.png`、`案例8_任务7_NMS_IOU阈值对比.png`：单张样例后处理参数对照（报告图 6、图 7）
- `案例8_任务7_全测试集阈值扫描.png`：全 36 张实例数随阈值变化曲线（报告图 12）
- `案例8_任务8_Box_PR曲线.png`、`案例8_任务8_Mask_PR曲线.png`、`案例8_任务8_混淆矩阵.png`：官方评价图（报告图 8、图 9、图 10）
- `案例8_任务8_验证集预测样例.jpg`、`案例8_任务8_验证集标注样例.jpg`：官方评价附带的验证集样例（备用）
- `案例8_任务9_错误样本Top3.png`：错误最多的三个样本（报告图 11）

## 6. 上传 GitHub

方式 A（脚本自动建库并推送，推荐在 Git Bash 中运行）：先在 GitHub → Settings → Developer settings → Personal access tokens → Tokens (fine-grained) 生成仅含 `Contents: Read and write` 与 `Metadata: Read` 权限的 token，然后：

```bash
export GITHUB_TOKEN="你的token"
bash push_to_github.sh            # 默认仓库名 pcb-yolov8m-seg-course-design
# 或 bash push_to_github.sh 自定义仓库名
```

token 仅从环境变量读取，不会写入文件或 `.git/config`。

方式 B（网页手动建库）：在 GitHub 网页新建公开空仓库，然后在本目录执行：

```bash
git init && git add -A && git commit -m "Add YOLOv8m-seg PCB defect detection reproduction"
git remote add origin https://github.com/<用户名>/<仓库名>.git
git push -u origin main
```

## 7. 参考文献

1. JOCHER G, CHAURASIA A, QIU J. Ultralytics YOLOv8 (Version 8.0.0)[EB/OL]. 2023. https://github.com/ultralytics/ultralytics.
2. CHAITHANYA A S, DEVI L N. Precise PCB defect detection via instance segmentation using YOLOv7 and YOLOv8[J]. Journal of Electronic Imaging, 2025, 34(3): 033018.
3. 范博淦, 王淑青, 陈开元. 基于改进YOLOv8的印刷电路板缺陷检测模型[J]. 现代电子技术, 2025, 48(11): 144-150.
4. 邓文斌, 郭怡希, 林源强, 等. PCB-YOLO:改进YOLOv8n的PCB微小缺陷轻量化检测方法[J]. 光电工程, 2026, 53(2): 250252.
5. 吴一全, 赵朗月, 苑玉彬, 等. 基于机器视觉的PCB缺陷检测算法研究现状及展望[J]. 仪器仪表学报, 2022, 43(8): 1-17.
