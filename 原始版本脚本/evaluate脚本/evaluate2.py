import cv2
import json
import os
import argparse
from tqdm import tqdm
import numpy as np
# 直接导入修改后的 main
from main2 import MathGraderSystem

# ================= 配置 =================
DEFAULT_YOLO = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt"
DEFAULT_OCR = "/workspace/PaddleOCR/inference/math_rec"
DEFAULT_DICT = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
DEFAULT_LABEL = "/workspace/PaddleOCR/dataset/rec_train_label.txt"
# =======================================

def normalize_text(text):
    """简单的文本标准化，用于字符串比对"""
    if text is None: return ""
    text = text.replace(" ", "")
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("÷", "/")
    return text

def resolve_image_path(original_path, label_file):
    if os.path.exists(original_path): return original_path
    filename = os.path.basename(original_path)
    candidates = [
        os.path.join(os.path.dirname(label_file), filename),
        os.path.join("/workspace/PaddleOCR/dataset/images", filename),
        os.path.join("./dataset/images", filename)
    ]
    for p in candidates:
        if os.path.exists(p): return p
    return None

def run_evaluation(system, label_file):
    if not os.path.exists(label_file):
        print("❌ 标签文件不存在")
        return

    with open(label_file, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]

    stats = {"gt_total": 0, "det_total": 0, "correct": 0}
    bad_cases = []

    print(f"🚀 开始评估 {len(lines)} 张图片 (Direct Main Mode)...")

    for line in tqdm(lines):
        try:
            parts = line.split("\t", 1)
            raw_path, json_data = parts[0], parts[1]
            gt_data = json.loads(json_data)
            # 获取 GT 文本列表
            gt_list = [normalize_text(item['transcription']) for item in gt_data]
        except:
            continue

        img_path = resolve_image_path(raw_path, label_file)
        if not img_path: continue
        
        frame = cv2.imread(img_path)
        if frame is None: continue

        stats["gt_total"] += len(gt_list)

        # =======================================================
        # 核心：直接调用 main.py 的逻辑
        # 这返回的是“Main 程序决定展示在屏幕上的所有算式”
        # =======================================================
        detected_items = system.detect_and_grade(frame)

        # 提取文本并标准化
        det_texts = [normalize_text(item['text']) for item in detected_items]
        
        stats["det_total"] += len(det_texts)

        # === 匹配逻辑 ===
        # 复制一份用于消除匹配
        current_gt = gt_list.copy()
        
        for det in det_texts:
            if det in current_gt:
                stats["correct"] += 1
                current_gt.remove(det) # 防止重复匹配
            else:
                # 记录误报 (False Positive)
                pass 
        
        # 记录没匹配上的情况
        if len(current_gt) > 0: # 漏检
            bad_cases.append({"img": raw_path, "missed": current_gt, "detected": det_texts})
        
        # 如果你想看多出来的检测 (幻觉)
        # remaining_det = [d for d in det_texts if d not in gt_list]

    # === 计算指标 ===
    recall = stats["correct"] / stats["gt_total"] if stats["gt_total"] > 0 else 0
    # Precision = 只要输出了结果，结果对不对
    precision = stats["correct"] / stats["det_total"] if stats["det_total"] > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print("\n" + "="*60)
    print("📊 直接评估报告 (调用 Main.detect_and_grade)")
    print("="*60)
    print(f"Total GT (试卷题目总数): {stats['gt_total']}")
    print(f"Total Det (系统有效输出): {stats['det_total']}")
    print(f"Correct (正确识别):     {stats['correct']}")
    print("-" * 60)
    print(f"✅ Recall (查全率):    {recall*100:.2f}%")
    print(f"🎯 Precision (准确率): {precision*100:.2f}%")
    print(f"⚖️  F1-Score:         {f1:.4f}")
    print("="*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo", type=str, default=DEFAULT_YOLO)
    parser.add_argument("--ocr_dir", type=str, default=DEFAULT_OCR)
    parser.add_argument("--dict", type=str, default=DEFAULT_DICT)
    parser.add_argument("--label", type=str, default=DEFAULT_LABEL)
    args = parser.parse_args()

    # 初始化系统（只加载一次）
    system = MathGraderSystem(args.yolo, args.ocr_dir, args.dict)
    
    run_evaluation(system, args.label)