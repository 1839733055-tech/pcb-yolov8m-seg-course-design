"""Full-test-set confidence / NMS-IoU threshold sweep for Case 8 (YOLOv8m-seg).

Runs on the local course environment (D:\\cadreasoner_env_v2\\python.exe).
Produces results/threshold_sweep_full.csv and a two-panel figure of
instance counts vs thresholds, using the same greedy matching rule as
the case-8 manual: same class and Box IoU >= 0.5.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

CONF_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80]
IOU_VALUES = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
BASE_CONF = 0.25
BASE_IOU = 0.50
MATCH_IOU = 0.50


def load_ground_truth(image_files: list[Path], label_dir: Path) -> dict[str, list[dict]]:
    gt = {}
    for p in image_files:
        with Image.open(p) as im:
            w, h = im.size
        lp = label_dir / (p.stem + ".txt")
        records = []
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = [float(x) for x in line.split() if x.strip()]
                if len(parts) < 7:
                    continue
                cls = int(parts[0])
                coords = np.asarray(parts[1:], dtype=float).reshape(-1, 2)
                coords[:, 0] *= w
                coords[:, 1] *= h
                x1, y1 = coords.min(axis=0)
                x2, y2 = coords.max(axis=0)
                records.append({"class_id": cls, "box": [float(x1), float(y1), float(x2), float(y2)]})
        gt[p.name] = records
    return gt


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def greedy_match(preds: list[dict], gts: list[dict]) -> tuple[int, int, int]:
    """Same-class + Box IoU>=0.5 greedy matching; returns TP, FP, FN."""
    candidates = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            if p["class_id"] != g["class_id"]:
                continue
            iou = box_iou(p["box"], g["box"])
            if iou >= MATCH_IOU:
                candidates.append((iou, pi, gi))
    candidates.sort(reverse=True)
    used_p, used_g = set(), set()
    for _, pi, gi in candidates:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
    return len(used_p), len(preds) - len(used_p), len(gts) - len(used_g)


def predict_counts(model, image_files: list[Path], conf: float, iou: float, device: str) -> dict[str, list[dict]]:
    batch = 8 if device != "cpu" else 2
    out = {}
    for start in range(0, len(image_files), batch):
        paths = image_files[start : start + batch]
        results = model.predict(
            source=[str(p) for p in paths],
            conf=conf, iou=iou, imgsz=640, device=device,
            retina_masks=True, verbose=False,
        )
        for p, r in zip(paths, results):
            rows = []
            if r.boxes is not None:
                boxes = r.boxes.xyxy.detach().cpu().numpy()
                confs = r.boxes.conf.detach().cpu().numpy()
                classes = r.boxes.cls.detach().cpu().numpy().astype(int)
                for box, c, cls in zip(boxes, confs, classes):
                    rows.append({"class_id": int(cls), "box": [float(v) for v in box], "confidence": float(c)})
            out[p.name] = rows
    return out


def evaluate(model, image_files, gt, conf: float, iou: float, device: str, parameter: str) -> dict:
    preds = predict_counts(model, image_files, conf, iou, device)
    tp = fp = fn = 0
    total = 0
    conf_sum = 0.0
    for name, rows in preds.items():
        t, f, n = greedy_match(rows, gt[name])
        tp += t
        fp += f
        fn += n
        total += len(rows)
        conf_sum += sum(r["confidence"] for r in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "parameter": parameter,
        "conf": conf,
        "nms_iou": iou,
        "predicted_instances": total,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "mean_confidence": round(conf_sum / total, 4) if total else 0.0,
    }


def plot_curves(rows: list[dict], out_png: Path):
    conf_rows = [r for r in rows if r["parameter"] == "confidence"]
    iou_rows = [r for r in rows if r["parameter"] == "nms_iou"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, data, xkey, xlabel, title in [
        (axes[0], conf_rows, "conf", "Confidence threshold", "Full test set (36 images): confidence sweep"),
        (axes[1], iou_rows, "nms_iou", "NMS IoU threshold", "Full test set (36 images): NMS IoU sweep"),
    ]:
        xs = [r[xkey] for r in data]
        ax.plot(xs, [r["predicted_instances"] for r in data], "o-", lw=2, color="#1f77b4", label="Predictions")
        ax.plot(xs, [r["tp"] for r in data], "s--", lw=1.6, color="#2ca02c", label="TP (matched)")
        ax.plot(xs, [r["fp"] for r in data], "^--", lw=1.6, color="#d62728", label="FP")
        ax.plot(xs, [r["fn"] for r in data], "v--", lw=1.6, color="#ff7f0e", label="FN")
        ax.axvline(BASE_CONF if xkey == "conf" else BASE_IOU, color="gray", ls=":", lw=1.2,
                   label="Baseline (conf=0.25, iou=0.50)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Instance count")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True, help="cadreasoner_package root")
    ap.add_argument("--weights", required=True, help="path to best.pt")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-png", required=True)
    args = ap.parse_args()

    root = Path(args.project_root)
    img_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/images/test"
    label_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/labels/test"
    image_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gt = load_ground_truth(image_files, label_dir)
    total_gt = sum(len(v) for v in gt.values())
    print(f"images={len(image_files)} gt_instances={total_gt}", flush=True)

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    rows = []
    for c in CONF_VALUES:
        row = evaluate(model, image_files, gt, c, BASE_IOU, device, "confidence")
        rows.append(row)
        print("conf", row, flush=True)
    for iou in IOU_VALUES:
        row = evaluate(model, image_files, gt, BASE_CONF, iou, device, "nms_iou")
        rows.append(row)
        print("iou", row, flush=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot_curves(rows, Path(args.out_png))
    print("WROTE", out_csv, args.out_png, flush=True)


if __name__ == "__main__":
    main()
