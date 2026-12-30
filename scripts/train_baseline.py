"""Train and evaluate a lightweight YOLOv8n-seg baseline on the same PCB test set.

Purpose: provide a genuine *model* baseline (not only a threshold baseline) for
the YOLOv8m-seg course design.  Backbone/neck weights are transferred from the
course package's COCO-pretrained yolov8n.pt (offline), then fine-tuned on the
same 128-image train split with the identical 36-image test split and
conf=0.25 / iou=0.50 inference protocol.

Run with:
  "D:/cadreasoner_env_v2/python.exe" scripts/train_baseline.py \
      --project-root "D:/cadreasoner_package/cadreasoner_package" \
      --out-dir "C:/Users/Administrator/WorkBuddy/2026-12-30-14-44-30/output/20261230-course-design/github-repo/results"
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_sweep import box_iou, load_ground_truth

CLASS_NAMES = {0: "dry_joint", 1: "incorrect_installation", 2: "pcb_damage", 3: "short_circuit"}
SEED = 20260922
CONF = 0.25
IOU = 0.50
EPOCHS = 30


def per_class_stats(preds: dict, gt: dict) -> dict:
    stats = {c: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for c in CLASS_NAMES}
    for name, gts in gt.items():
        prs = preds.get(name, [])
        for g in gts:
            stats[g["class_id"]]["gt"] += 1
        for p in prs:
            stats[p["class_id"]]["pred"] += 1
        cands = []
        for pi, p in enumerate(prs):
            for gi, g in enumerate(gts):
                if p["class_id"] != g["class_id"]:
                    continue
                iou = box_iou(p["box"], g["box"])
                if iou >= 0.50:
                    cands.append((iou, pi, gi))
        cands.sort(reverse=True)
        up, ug = set(), set()
        for _, pi, gi in cands:
            if pi not in up and gi not in ug:
                up.add(pi)
                ug.add(gi)
                stats[prs[pi]["class_id"]]["tp"] += 1
        for pi, p in enumerate(prs):
            if pi not in up:
                stats[p["class_id"]]["fp"] += 1
        for gi, g in enumerate(gts):
            if gi not in ug:
                stats[g["class_id"]]["fn"] += 1
    return stats


def predict_rows(model, image_files: list[Path]) -> dict:
    out = {}
    for start in range(0, len(image_files), 8):
        paths = image_files[start : start + 8]
        results = model.predict(
            source=[str(p) for p in paths],
            conf=CONF, iou=IOU, imgsz=640, device=0,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    root = Path(args.project_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_yaml = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/data.yaml"
    img_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/images/test"
    label_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/labels/test"
    coco_n = root / "CADReasoner/course_materials/06_源代码/yolov8n.pt"
    image_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    gt = load_ground_truth(image_files, label_dir)

    model = YOLO("yolov8n-seg.yaml").load(str(coco_n))
    info = model.info(verbose=False, imgsz=640)
    print("baseline model info:", info, flush=True)

    model.train(
        data=str(data_yaml), epochs=args.epochs, imgsz=640, batch=8,
        device=0, workers=0, seed=SEED, patience=0, plots=False,
        project=str(out_dir / "runs"), name="baseline_yolov8n_seg",
        exist_ok=True, verbose=False,
    )
    best = out_dir / "runs/baseline_yolov8n_seg/weights/best.pt"
    model = YOLO(str(best))

    # Official val metrics on the same test split
    val = model.val(data=str(data_yaml), split="test", imgsz=640, batch=2,
                    workers=0, device=0, conf=0.001, plots=False, verbose=False)
    box = val.box
    mask = val.seg
    metrics = {
        "model": "YOLOv8n-seg (COCO-pretrained backbone + 30 epochs on train split)",
        "params": int(sum(p.numel() for p in model.model.parameters())),
        "layers": len(model.model.model),
        "box_precision": round(float(box.mp), 4),
        "box_recall": round(float(box.mr), 4),
        "box_map50": round(float(box.map50), 4),
        "box_map5095": round(float(box.map), 4),
        "mask_precision": round(float(mask.mp), 4),
        "mask_recall": round(float(mask.mr), 4),
        "mask_map50": round(float(mask.map50), 4),
        "mask_map5095": round(float(mask.map), 4),
    }
    with (out_dir / "baseline_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics.keys()))
        w.writeheader()
        w.writerow(metrics)

    stats = per_class_stats(predict_rows(model, image_files), gt)
    with (out_dir / "baseline_class_stats.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "defect_type", "gt", "pred", "tp", "fp", "fn", "precision", "recall", "f1"])
        for c, name in CLASS_NAMES.items():
            s = stats[c]
            p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
            r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            w.writerow([c, name, s["gt"], s["pred"], s["tp"], s["fp"], s["fn"],
                        round(p, 4), round(r, 4), round(f1, 4)])

    print("BASELINE METRICS", json.dumps(metrics, ensure_ascii=False), flush=True)
    print("BASELINE CLASS STATS", json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
