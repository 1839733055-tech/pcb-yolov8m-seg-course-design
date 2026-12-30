#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总案例8（YOLOv8m PCB 缺陷实例分割）的实测评价结果。

读取 results/ 下的官方指标、阈值对照与逐图误差 CSV，输出 Markdown 表格。
仅使用 Python 标准库，可在任意 Python 3.8+ 环境直接运行。

用法：
    python scripts/summarize_metrics.py
    python scripts/summarize_metrics.py --dir results --out summary.md
"""

import argparse
import csv
import os
from collections import Counter


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value, digits=4):
    return f"{float(value):.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description="Summarize YOLOv8m PCB segmentation metrics")
    ap.add_argument("--dir", default="results", help="directory containing result CSVs")
    ap.add_argument("--out", default=None, help="optional Markdown output file")
    args = ap.parse_args()

    official = read_csv(os.path.join(args.dir, "official_metrics.csv"))[0]
    thresholds = read_csv(os.path.join(args.dir, "threshold_comparison.csv"))
    errors = read_csv(os.path.join(args.dir, "error_summary.csv"))
    preds = read_csv(os.path.join(args.dir, "batch_predictions.csv"))

    total_keys = [
        "ground_truth_count", "prediction_count", "matched_count",
        "false_positive_count", "false_negative_count",
    ]
    totals = {k: sum(int(r[k]) for r in errors) for k in total_keys}
    matched = [r for r in errors if float(r["matched_count"]) > 0]
    mean_box_iou = sum(float(r["mean_box_iou"]) for r in matched) / len(matched)
    mean_mask_iou = sum(float(r["mean_mask_iou"]) for r in matched) / len(matched)
    class_counts = Counter(r["defect_type_zh"] for r in preds)
    mean_conf = sum(float(r["confidence"]) for r in preds) / len(preds)

    lines = ["# 实测指标汇总（案例8 · YOLOv8m-seg）", ""]
    lines += [
        "## 1. 官方 Box / Mask 指标", "",
        "| 指标 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Box | {} | {} | {} | {} |".format(
            fmt(official["box_precision"]), fmt(official["box_recall"]),
            fmt(official["box_map50"]), fmt(official["box_map5095"])),
        "| Mask | {} | {} | {} | {} |".format(
            fmt(official["mask_precision"]), fmt(official["mask_recall"]),
            fmt(official["mask_map50"]), fmt(official["mask_map5095"])),
        "",
    ]
    lines += [
        "## 2. 逐图几何 IoU 与误差统计", "",
        "- 测试图像：{} 张；标注实例：{}；预测实例：{}".format(
            len(errors), totals["ground_truth_count"], totals["prediction_count"]),
        "- 成功匹配：{}；误检 FP：{}；漏检 FN：{}".format(
            totals["matched_count"], totals["false_positive_count"], totals["false_negative_count"]),
        "- 有匹配图像的平均 Box IoU：{}；平均 Mask IoU：{}".format(
            fmt(mean_box_iou), fmt(mean_mask_iou)),
        "",
    ]
    lines += ["## 3. 后处理阈值对照", "", "| 参数 | 取值 | 单张样例检测数 |", "| --- | ---: | ---: |"]
    for r in thresholds:
        lines.append("| {} | {} | {} |".format(r["parameter"], r["value"], r["detection_count"]))
    lines += ["", "## 4. 预测类别分布与平均置信度", ""]
    for name, count in class_counts.most_common():
        lines.append("- {}：{}".format(name, count))
    lines += ["- 平均置信度：{}".format(fmt(mean_conf)), ""]

    text = "\n".join(lines)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print("written:", args.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
