#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整评估脚本：benchmark.py

用法示例：
python benchmark.py \
  --yolo /workspace/my_yolo_project/runs/obb/train2/weights/best.pt \
  --ocr_dir /workspace/PaddleOCR/inference/math_rec \
  --dict /workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt \
  --label /workspace/PaddleOCR/dataset/rec_train_label.txt \
  --out results_eval.json

输出：
- 控制台打印指标（Recall, Precision, F1）
- 保存详情到 --out（默认 results_eval.json）
"""
import os
import sys
import json
import time
import argparse
import traceback
import difflib

import cv2
import numpy as np

from main import MathGraderSystem  # 依赖你项目中的 main.py
from tqdm import tqdm

import time, gc, json
try:
    import torch
except Exception:
    torch = None

# ----------------- helper functions -----------------
def normalize_text(text: str) -> str:
    if text is None:
        return ""
    text = text.replace(" ", "")
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("÷", "/")
    return text.strip()

def _safe_flatten_arr(arr):
    a = np.array(arr)
    return a.reshape(-1)

def get_points_from_obb(obb):
    """
    从 ultralytics obb 对象中提取 8 个坐标（x1,y1,...,x4,y4）
    支持不同 shape 返回 (8,) 或 (1,8)
    返回 None 表示未找到
    """
    # 常见属性名：xyxyxyxy
    pts = None
    if hasattr(obb, "xyxyxyxy"):
        try:
            arr = obb.xyxyxyxy.cpu().numpy()
            arr = arr.reshape(-1)
            pts = arr.tolist()
        except Exception:
            try:
                arr = np.asarray(obb.xyxyxyxy)
                arr = arr.reshape(-1)
                pts = arr.tolist()
            except Exception:
                pts = None
    elif hasattr(obb, "xyxy"):
        # 退回到 4 元素 bbox (x1,y1,x2,y2) -> 转换为 4 点
        try:
            arr = obb.xyxy.cpu().numpy().reshape(-1)
            x1,y1,x2,y2 = arr.tolist()
            pts = [x1,y1, x2,y1, x2,y2, x1,y2]
        except Exception:
            pts = None
    else:
        try:
            arr = np.asarray(obb)
            arr = arr.reshape(-1)
            if arr.size == 8:
                pts = arr.tolist()
            elif arr.size == 4:
                x1,y1,x2,y2 = arr.tolist()
                pts = [x1,y1,x2,y1,x2,y2,x1,y2]
        except Exception:
            pts = None
    if pts is None:
        return None
    # 转为 float 并返回 shape (4,2)
    try:
        pts = [float(x) for x in pts]
    except Exception:
        pass
    if len(pts) != 8:
        return None
    poly = np.array(pts, dtype=np.float32).reshape((4,2))
    return poly

def polygon_iou(poly1, poly2, img_shape):
    """
    用 mask 计算两个多边形的 IoU。
    poly1, poly2: array-like (4,2) 或任意多边形点集
    img_shape: (h, w, ...) 用于创建 mask
    返回 IoU（float）
    """
    h, w = img_shape[0], img_shape[1]
    if h <= 0 or w <= 0:
        return 0.0
    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask2 = np.zeros((h, w), dtype=np.uint8)
    pts1 = np.array(poly1, dtype=np.int32).reshape((-1,1,2))
    pts2 = np.array(poly2, dtype=np.int32).reshape((-1,1,2))
    try:
        cv2.fillPoly(mask1, [pts1], 255)
        cv2.fillPoly(mask2, [pts2], 255)
    except Exception:
        return 0.0
    inter = cv2.bitwise_and(mask1, mask2)
    union = cv2.bitwise_or(mask1, mask2)
    inter_area = int(np.count_nonzero(inter))
    union_area = int(np.count_nonzero(union))
    if union_area == 0:
        return 0.0
    return inter_area / union_area

def fuzzy_match_score(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()

# ----------------- Evaluator -----------------
class Evaluator:
    def __init__(self, system: MathGraderSystem, label_file: str,
                 score_thresh=0.85, fuzzy_thresh=0.92, iou_thresh=0.3,
                 output_path="results_eval.json"):
        self.system = system
        self.label_file = label_file
        self.score_thresh = score_thresh
        self.fuzzy_thresh = fuzzy_thresh
        self.iou_thresh = iou_thresh
        self.output_path = output_path

    def resolve_image_path(self, original_path):
        if os.path.exists(original_path):
            return original_path
        filename = os.path.basename(original_path)
        candidates = [
            os.path.join(os.path.dirname(self.label_file), filename),
            os.path.join("./dataset/images", filename),
            os.path.join("/workspace/PaddleOCR/dataset/images", filename),
            os.path.join("./images", filename)
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def parse_label_line(self, line):
        """
        期望每行形如: <image_path>\t<json_labels>
        json_labels 是列表 [{'transcription': '1+1=2', 'points': [x1,y1,...,x4,y4] (optional)}, ...]
        返回 (img_path, gt_items) 其中 gt_items 每项为 {'text':..., 'points': np.array 或 None}
        """
        parts = line.split("\t", 1)
        if len(parts) < 2:
            return None, []
        raw_path, json_data = parts[0].strip(), parts[1].strip()
        try:
            labels = json.loads(json_data)
            gt = []
            for it in labels:
                text = normalize_text(it.get("transcription") if isinstance(it, dict) else str(it))
                pts = None
                # 尝试从多个可能字段读取 pts
                if isinstance(it, dict):
                    if "points" in it and it["points"]:
                        try:
                            arr = np.array(it["points"], dtype=np.float32).reshape(-1)
                            if arr.size == 8:
                                pts = arr.reshape((4,2))
                        except Exception:
                            pass
                    elif "bbox" in it and it["bbox"]:
                        # bbox 可能为 [x1,y1,x2,y2]
                        try:
                            b = np.array(it["bbox"], dtype=np.float32).reshape(-1)
                            if b.size == 4:
                                x1,y1,x2,y2 = b.tolist()
                                pts = np.array([ [x1,y1],[x2,y1],[x2,y2],[x1,y2] ], dtype=np.float32)
                        except Exception:
                            pass
                gt.append({"text": text, "points": pts})
            return raw_path, gt
        except Exception as e:
            return raw_path, []

    def run(self):
        if not os.path.exists(self.label_file):
            print(f"❌ 错误: 找不到标签文件 {self.label_file}")
            return

        with open(self.label_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        stats = {
            "total_images": 0,
            "total_gt": 0,
            "total_pred": 0,   # 与 main.run 的 total_count 口径对齐：仅统计被 OCR 识别并可评分的预测
            "correct": 0,
            "time": 0.0
        }
        bad_cases = []
        errors = []

        for idx, line in enumerate(tqdm(lines, desc="Evaluating")):
            raw_path, gt_items = self.parse_label_line(line)
            if raw_path is None:
                errors.append({"line_idx": idx, "err": "label parse fail"})
                continue

            img_path = self.resolve_image_path(raw_path)
            if img_path is None:
                errors.append({"line_idx": idx, "img": raw_path, "err": "image not found"})
                continue

            frame = cv2.imread(img_path)
            if frame is None:
                errors.append({"img": img_path, "err": "cv2.imread failed"})
                continue

            stats["total_images"] += 1
            stats["total_gt"] += len(gt_items)

            t0 = time.time()
            try:
                results = self.system.yolo_model.predict(frame, conf=0.25, iou=0.5, verbose=False)[0]
            except Exception as e:
                errors.append({"img": img_path, "err": f"yolo error: {e}"})
                continue
            t1 = time.time()

            predicted_list = []  # 每项 {'text':..., 'points': np.array, 'score': float}

            if getattr(results, "obb", None) is not None:
                # 遍历预测 obb
                for obb in results.obb:
                    try:
                        pts = get_points_from_obb(obb)
                        if pts is None:
                            continue
                        # 裁剪与矫正
                        crop_img = self.system.crop_and_rectify(frame, pts, padding=0.15)
                        h, w = crop_img.shape[:2]
                        if h < 64:
                            crop_img = cv2.resize(crop_img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

                        # OCR
                        try:
                            ocr_res = self.system.ocr_model.ocr(crop_img, det=False, rec=True, cls=False)
                        except Exception as e:
                            errors.append({"img": img_path, "err": f"ocr error: {e}"})
                            continue

                        if not (ocr_res and ocr_res[0]):
                            continue
                        text, score = ocr_res[0][0]
                        if score < self.score_thresh:
                            continue

                        # judge_equation 判断（与 main.run 保持一致：若格式错误/非算式/无法计算 则不计入预测）
                        try:
                            is_correct_flag, correct_val, err_msg = self.system.judge_equation(text)
                        except Exception as e:
                            errors.append({"img": img_path, "err": f"judge_equation error: {e}", "text": text})
                            continue

                        if err_msg in ["非算式", "格式错", "无法计算", "未作答"]:
                            # 不计入预测（与 main.run 口径一致）
                            continue

                        predicted_list.append({
                            "text": normalize_text(text),
                            "points": pts,
                            "score": float(score)
                        })
                    except Exception as e:
                        errors.append({"img": img_path, "err": f"predict loop error: {e}"})
                        traceback.print_exc()
                        continue

            stats["time"] += (time.time() - t0)
            stats["total_pred"] += len(predicted_list)

            # 匹配 GT <-> Pred
            # 如果 GT 包含 points，则使用 IoU 匹配，否则做 per-image 文本集合匹配
            if any([g.get("points") is not None for g in gt_items]) and len(predicted_list) > 0:
                # 带空间匹配的流程
                used_preds = set()
                for gi, g in enumerate(gt_items):
                    gt_text = g.get("text", "")
                    gt_pts = g.get("points")
                    matched = False
                    if gt_pts is None:
                        # 如果该 GT 没有 bbox，则 fallback 为文本匹配
                        # 尝试在未使用的 preds 中匹配文本（精确或模糊）
                        for pj, p in enumerate(predicted_list):
                            if pj in used_preds:
                                continue
                            pred_text = p["text"]
                            if pred_text == gt_text:
                                stats["correct"] += 1
                                used_preds.add(pj)
                                matched = True
                                break
                            else:
                                sc = fuzzy_match_score(gt_text, pred_text)
                                if sc >= self.fuzzy_thresh:
                                    stats["correct"] += 1
                                    used_preds.add(pj)
                                    matched = True
                                    break
                        if not matched:
                            bad_cases.append({"img": os.path.basename(img_path), "exp": gt_text, "act": [p["text"] for p in predicted_list]})
                        continue

                    # 对于有 gt bbox 的情况，计算 IoU 并挑选 IoU>=阈值的预测
                    best_pred_idx = None
                    best_iou = 0.0
                    for pj, p in enumerate(predicted_list):
                        if pj in used_preds:
                            continue
                        iou = polygon_iou(gt_pts, p["points"], frame.shape)
                        if iou > best_iou:
                            best_iou = iou
                            best_pred_idx = pj
                    if best_pred_idx is not None and best_iou >= self.iou_thresh:
                        # 在box上匹配上了，再做文本匹配（优先精确，次选模糊）
                        pred_text = predicted_list[best_pred_idx]["text"]
                        if pred_text == gt_text:
                            stats["correct"] += 1
                            used_preds.add(best_pred_idx)
                            matched = True
                        else:
                            sc = fuzzy_match_score(gt_text, pred_text)
                            if sc >= self.fuzzy_thresh:
                                stats["correct"] += 1
                                used_preds.add(best_pred_idx)
                                matched = True
                            else:
                                # 文本不匹配，记为错误
                                bad_cases.append({"img": os.path.basename(img_path), "exp": gt_text, "act": pred_text, "iou": best_iou})
                                used_preds.add(best_pred_idx)  # 已消费这个预测
                                matched = False
                    else:
                        # 没有匹配到预测
                        bad_cases.append({"img": os.path.basename(img_path), "exp": gt_text, "act": []})
            else:
                # 无 GT bbox（或没有任何预测），做 per-image text-set 匹配
                detected_texts = [p["text"] for p in predicted_list]
                detected_copy = detected_texts.copy()
                for g in gt_items:
                    gt_text = g.get("text", "")
                    # 精确优先
                    if gt_text in detected_copy:
                        stats["correct"] += 1
                        detected_copy.remove(gt_text)
                    else:
                        # 模糊匹配
                        best = None
                        best_score = 0.0
                        for dt in detected_copy:
                            sc = fuzzy_match_score(gt_text, dt)
                            if sc > best_score:
                                best_score = sc
                                best = dt
                        if best is not None and best_score >= self.fuzzy_thresh:
                            stats["correct"] += 1
                            detected_copy.remove(best)
                        else:
                            bad_cases.append({"img": os.path.basename(img_path), "exp": gt_text, "act": detected_texts})

        # 结束所有图片，统计并输出
        recall = stats["correct"] / stats["total_gt"] if stats["total_gt"] > 0 else 0.0
        precision = stats["correct"] / stats["total_pred"] if stats["total_pred"] > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        summary = {
            "images": stats["total_images"],
            "gt_count": stats["total_gt"],
            "pred_count": stats["total_pred"],
            "correct": stats["correct"],
            "recall": recall,
            "precision": precision,
            "f1": f1,
            "total_time_s": stats["time"],
            "avg_time_per_image_s": (stats["time"] / stats["total_images"]) if stats["total_images"]>0 else None,
            "bad_cases_sample": bad_cases[:200],
            "errors_sample": errors[:200],
            "notes": "如果标注不含 bbox，则采用 per-image 文本集合匹配（无法评估定位准确性）。"
        }

        print("\n" + "="*60)
        print(f"Images: {summary['images']}")
        print(f"GT total: {summary['gt_count']}")
        print(f"Pred (recognized & score>=thr & judge可评分): {summary['pred_count']}")
        print(f"Correct matches: {summary['correct']}")
        print(f"Recall: {summary['recall']*100:.2f}%")
        print(f"Precision: {summary['precision']*100:.2f}%")
        print(f"F1: {summary['f1']:.4f}")
        print(f"Total eval time: {summary['total_time_s']:.2f}s, avg per image: {summary['avg_time_per_image_s']}")
        print("="*60)

        # 保存结果到文件
        try:
            with open(self.output_path, "w", encoding="utf-8") as fo:
                json.dump(summary, fo, ensure_ascii=False, indent=2)
            print(f"结果已保存为 {self.output_path}")
        except Exception as e:
            print(f"保存结果文件失败: {e}")

# ----------------- CLI -----------------
def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MathGraderSystem on labeled dataset")
    parser.add_argument("--yolo", type=str, required=True, help="YOLO model path (.pt)")
    parser.add_argument("--ocr_dir", type=str, required=True, help="PaddleOCR rec model dir")
    parser.add_argument("--dict", type=str, required=True, help="PaddleOCR rec char dict path")
    parser.add_argument("--label", type=str, required=True, help="Label file path")
    parser.add_argument("--out", type=str, default="results_eval.json", help="Output json file")
    parser.add_argument("--score_thresh", type=float, default=0.85, help="OCR score threshold")
    parser.add_argument("--fuzzy_thresh", type=float, default=0.92, help="Fuzzy match threshold (0-1)")
    parser.add_argument("--iou_thresh", type=float, default=0.3, help="IoU threshold for box matching")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # 初始化系统（会加载 YOLO 和 PaddleOCR）
    print("初始化 MathGraderSystem（可能耗时，加载模型中...）")
    system = MathGraderSystem(args.yolo, args.ocr_dir, args.dict)

    evaluator = Evaluator(system,
                          label_file=args.label,
                          score_thresh=args.score_thresh,
                          fuzzy_thresh=args.fuzzy_thresh,
                          iou_thresh=args.iou_thresh,
                          output_path=args.out)
    
    
    evaluator.run()
