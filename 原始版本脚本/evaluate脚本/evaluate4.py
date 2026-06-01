import json
import os
import cv2
import numpy as np
import csv
from sympy import sympify, simplify
import Levenshtein

# 引入你的类
try:
    from main import MathGraderSystem
except ImportError:
    print("请确保 math_grader.py 在当前目录下")
    exit()

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    if union_area == 0: return 0
    return inter_area / union_area

def get_ground_truth_logic(text):
    text = text.replace(" ", "")
    if "=" not in text: return None
    try:
        lhs, rhs = text.split("=")
        lhs = lhs.replace("×", "*").replace("x", "*").replace("÷", "/")
        rhs = rhs.replace("×", "*").replace("x", "*").replace("÷", "/")
        correct_val = sympify(lhs, rational=True)
        student_val = sympify(rhs, rational=True)
        return simplify(correct_val - student_val) == 0
    except:
        return None

def evaluate(system, json_path, images_dir, output_csv="evaluation_results.csv"):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 准备写入 CSV
    csv_file = open(output_csv, 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    # 写入表头
    csv_writer.writerow(['Image', 'GT Text', 'Pred Text', 'OCR Status', 'Logic Status'])

    total_gt = 0
    total_pred = 0
    true_positives = 0
    ocr_correct_count = 0
    ocr_distances = []
    logic_correct_count = 0
    matched_items_count = 0

    print(f"{'Image':<10} | {'GT Text':<20} | {'Pred Text':<20} | {'OCR':<5} | {'Logic':<5}")
    print("-" * 70)

    for task in data:
        # 获取图片名称逻辑 (同前)
        image_name = ""
        if 'data' in task and 'image' in task['data']:
            image_name = os.path.basename(task['data']['image'])
        else:
             image_name = f"{task.get('id', 'unknown')}.jpg"
             if task.get('id') == 651: image_name = "181.jpg"

        img_path = os.path.join(images_dir, image_name)
        if not os.path.exists(img_path):
            continue

        frame = cv2.imread(img_path)
        h_img, w_img = frame.shape[:2]
        
        predictions = system.detect_and_grade(frame)
        total_pred += len(predictions)

        gt_boxes = []
        for ann in task.get('annotations', []):
            for res in ann.get('result', []):
                if res['type'] == 'rectanglelabels':
                    val = res['value']
                    x = (val['x'] / 100) * w_img
                    y = (val['y'] / 100) * h_img
                    w = (val['width'] / 100) * w_img
                    h = (val['height'] / 100) * h_img
                    text = res.get('meta', {}).get('text', [""])[0]
                    gt_boxes.append({
                        'box': [x, y, x + w, y + h],
                        'text': text,
                        'is_correct': get_ground_truth_logic(text)
                    })
        total_gt += len(gt_boxes)

        matched_gt_indices = set()
        
        for pred in predictions:
            pred_pts = pred['points']
            pred_box = [np.min(pred_pts[:, 0]), np.min(pred_pts[:, 1]),
                        np.max(pred_pts[:, 0]), np.max(pred_pts[:, 1])]

            best_iou = 0
            best_gt_idx = -1

            for idx, gt in enumerate(gt_boxes):
                if idx in matched_gt_indices: continue
                iou = compute_iou(pred_box, gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx
            
            if best_iou > 0.3:
                true_positives += 1
                matched_gt_indices.add(best_gt_idx)
                matched_items_count += 1
                gt_item = gt_boxes[best_gt_idx]
                
                dist = Levenshtein.distance(gt_item['text'], pred['text'])
                ocr_distances.append(dist)
                is_ocr_match = (dist == 0)
                if is_ocr_match: ocr_correct_count += 1
                
                system_judge = pred['is_correct']
                gt_judge = gt_item['is_correct']
                is_logic_match = False
                if gt_judge is not None and system_judge == gt_judge:
                    logic_correct_count += 1
                    is_logic_match = True
                
                ocr_str = 'OK' if is_ocr_match else 'ERR'
                logic_str = 'OK' if is_logic_match else 'ERR'

                # 打印到控制台
                print(f"{image_name[:10]:<10} | {gt_item['text']:<20} | {pred['text']:<20} | {ocr_str:<5} | {logic_str:<5}")
                
                # === 写入 CSV ===
                csv_writer.writerow([image_name, gt_item['text'], pred['text'], ocr_str, logic_str])

    csv_file.close() # 记得关闭文件

    # 计算并打印指标
    precision = true_positives / total_pred if total_pred > 0 else 0
    recall = true_positives / total_gt if total_gt > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    ocr_acc = ocr_correct_count / matched_items_count if matched_items_count > 0 else 0
    grading_acc = logic_correct_count / matched_items_count if matched_items_count > 0 else 0

    print("\n" + "="*30)
    print("       评估结果报告")
    print("="*30)
    print(f"检测框 (Detection): Precision={precision:.2%}, Recall={recall:.2%}, F1={f1:.2f}")
    print(f"识别与逻辑 (End-to-End): OCR Acc={ocr_acc:.2%}, Grading Acc={grading_acc:.2%}")
    print(f"详细日志已保存至: {output_csv}")
    print("="*30)

if __name__ == "__main__":
    YOLO_PATH = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt" 
    OCR_DIR = "/workspace/PaddleOCR/inference/math_rec"
    DICT_PATH = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
    JSON_PATH = "/workspace/PaddleOCR/dataset/project-metadata-final.json"
    IMAGES_DIR = "/workspace/PaddleOCR/dataset/images"
    
    math_sys = MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)
    evaluate(math_sys, JSON_PATH, IMAGES_DIR)