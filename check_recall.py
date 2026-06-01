import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

# 引入你的类
try:
    from main3 import MathGraderSystem
except ImportError:
    print("请确保 math_grader.py 在当前目录下")
    exit()

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    if inter_area == 0: return 0
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area

def check_missing_objects(system, json_path, images_dir):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_gt_count = 0
    total_missed_count = 0

    print(f"{'Image':<15} | {'Status':<8} | {'Missed Equation Text'}")
    print("-" * 60)

    for task in data:
        # 获取图片文件名
        image_name = ""
        if 'data' in task and 'image' in task['data']:
            image_name = os.path.basename(task['data']['image'])
        else:
            continue # 跳过无法识别文件名的

        img_path = os.path.join(images_dir, image_name)
        if not os.path.exists(img_path):
            continue

        # 1. 获取真值 (GT)
        frame = cv2.imread(img_path)
        h_img, w_img = frame.shape[:2]
        gt_boxes = []
        
        for ann in task.get('annotations', []):
            for res in ann.get('result', []):
                if res['type'] == 'rectanglelabels':
                    val = res['value']
                    x = (val['x'] / 100) * w_img
                    y = (val['y'] / 100) * h_img
                    w = (val['width'] / 100) * w_img
                    h = (val['height'] / 100) * h_img
                    text = res.get('meta', {}).get('text', ["N/A"])[0]
                    gt_boxes.append({'box': [x, y, x+w, y+h], 'text': text, 'matched': False})

        total_gt_count += len(gt_boxes)

        # 2. 获取预测 (Pred) - 注意：这里需要稍微调低 conf 以查看是否因为阈值被过滤
        # 使用你之前的类，但这里我们只关心检测框
        results = system.yolo_model.predict(frame, conf=0.15, verbose=False)[0] # 稍微调低conf做测试
        
        pred_boxes = []
        if results.obb is not None:
            for obb in results.obb:
                # 转为 xyxy
                pts = obb.xyxyxyxy.cpu().numpy()[0]
                x_min, y_min = np.min(pts[:,0]), np.min(pts[:,1])
                x_max, y_max = np.max(pts[:,0]), np.max(pts[:,1])
                pred_boxes.append([x_min, y_min, x_max, y_max])

        # 3. 匹配 (GT vs Pred)
        # 遍历所有 GT，看它是否被任何一个 Pred 覆盖
        for gt in gt_boxes:
            for p_box in pred_boxes:
                iou = compute_iou(gt['box'], p_box)
                if iou > 0.4: # 只要 IoU > 0.4 就算检测到了（放宽一点）
                    gt['matched'] = True
                    break # 这个 GT 找到了，跳出内层循环
        
        # 4. 打印漏检项
        for gt in gt_boxes:
            if not gt['matched']:
                print(f"{image_name[:15]:<15} | MISS ❌  | {gt['text']}")
                total_missed_count += 1

    # 总结
    recall = (total_gt_count - total_missed_count) / total_gt_count if total_gt_count > 0 else 0
    print("-" * 60)
    print(f"检查完成。")
    print(f"总真值数量: {total_gt_count}")
    print(f"漏检数量 (Missed): {total_missed_count}")
    print(f"当前 Recall (估算): {recall:.2%}")

if __name__ == "__main__":
    YOLO_PATH = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt" 
    # OCR 不需要加载，因为只看检测 recall
    # 为了兼容 MathGraderSystem 的 init，随便填个路径或者修改 MathGraderSystem 不加载 OCR
    # 这里假设你直接用之前的类
    OCR_DIR = "/workspace/PaddleOCR/inference/math_rec"
    DICT_PATH = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
    
    JSON_PATH = "/workspace/PaddleOCR/dataset/project-metadata-final.json"
    IMAGES_DIR = "/workspace/PaddleOCR/dataset/images"
    
    math_sys = MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)
    check_missing_objects(math_sys, JSON_PATH, IMAGES_DIR)