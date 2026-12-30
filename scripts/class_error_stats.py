"""Per-class GT / TP / FP / FN breakdown for YOLOv8m-seg on the 36-image test set.

Uses the same greedy matching rule as threshold_sweep.py (same class and
Box IoU >= 0.5) on the baseline conf=0.25 / iou=0.50 predictions exported in
results/batch_predictions.csv.  Produces results/class_error_stats.csv.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_sweep import box_iou, load_ground_truth

CLASS_NAMES = {0: "dry_joint", 1: "incorrect_installation", 2: "pcb_damage", 3: "short_circuit"}


def compute(pred_csv: Path, image_files: list[Path], label_dir: Path) -> list[dict]:
    gt = load_ground_truth(image_files, label_dir)
    preds = {}
    with pred_csv.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            preds.setdefault(row["image_name"], []).append({
                "class_id": int(row["class_id"]),
                "box": [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])],
                "confidence": float(row["confidence"]),
            })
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
    rows = []
    for c, name in CLASS_NAMES.items():
        s = stats[c]
        p = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else 0.0
        r = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"class_id": c, "defect_type": name, "gt": s["gt"], "pred": s["pred"],
                     "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
                     "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--pred-csv", required=True)
    ap.add_argument("--out-csv", required=True)
    args = ap.parse_args()
    root = Path(args.project_root)
    img_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/images/test"
    label_dir = root / "CADReasoner/pcb_defect_experiment_local/dataset_yolo/labels/test"
    image_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    rows = compute(Path(args.pred_csv), image_files, label_dir)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("WROTE", out)


if __name__ == "__main__":
    main()
