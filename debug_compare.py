import json
import os
import cv2
import numpy as np
from ultralytics import YOLO

# 引入你的类
try:
    from main import MathGraderSystem
except ImportError:
    print("请确保 math_grader.py 在当前目录下")
    exit()

def debug_visualization(system, json_path, images_dir, target_image_name):
    # 1. 读取 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 2. 找到对应图片的标注任务
    target_task = None
    for task in data:
        # 这里的判断逻辑根据你的实际情况调整，如果是根据 ID 或者 filename
        # 假设文件名包含在 data.image 中
        if 'data' in task and 'image' in task['data']:
            if target_image_name in task['data']['image']:
                target_task = task
                break
        # 备用方案：如果 JSON 里没有文件名，尝试用 ID 匹配 (根据你之前的逻辑)
        # if task.get('id') == 265: ... 
    
    if not target_task:
        print(f"在 JSON 中未找到图片: {target_image_name}")
        return

    # 3. 读取图片
    img_path = os.path.join(images_dir, target_image_name)
    frame = cv2.imread(img_path)
    if frame is None:
        print("图片读取失败")
        return
    
    h_img, w_img = frame.shape[:2]
    vis_img = frame.copy()

    # ==========================
    # 4. 绘制 GT (真值) - 绿色
    # ==========================
    gt_count = 0
    for ann in target_task.get('annotations', []):
        for res in ann.get('result', []):
            if res['type'] == 'rectanglelabels':
                val = res['value']
                x = int((val['x'] / 100) * w_img)
                y = int((val['y'] / 100) * h_img)
                w = int((val['width'] / 100) * w_img)
                h = int((val['height'] / 100) * h_img)
                
                # 画绿色矩形
                cv2.rectangle(vis_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(vis_img, "GT", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                gt_count += 1
    
    print(f"JSON 中标注数量 (GT): {gt_count}")

    # ==========================
    # 5. 绘制 Pred (预测) - 红色
    # ==========================
    predictions = system.detect_and_grade(frame)
    pred_count = len(predictions)
    print(f"YOLO 检测数量 (Pred): {pred_count}")

    for pred in predictions:
        points = pred['points'].astype(np.int32).reshape((-1, 1, 2))
        text = pred['text']
        
        # 画红色多边形
        cv2.polylines(vis_img, [points], isClosed=True, color=(0, 0, 255), thickness=2)
        
        # 标出识别文字
        px, py = points[0][0]
        cv2.putText(vis_img, text, (px, py+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # 6. 保存对比图
    save_path = "debug_compare.jpg"
    cv2.imwrite(save_path, vis_img)
    print(f"对比图已保存为: {save_path}")
    print("绿色框 = 人工标注(JSON)")
    print("红色框 = 模型检测(YOLO)")

if __name__ == "__main__":
    YOLO_PATH = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt" 
    OCR_DIR = "/workspace/PaddleOCR/inference/math_rec"
    DICT_PATH = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
    
    JSON_PATH = "/workspace/PaddleOCR/dataset/project-metadata-final-v2.json" # 用清洗过的
    IMAGES_DIR = "/workspace/PaddleOCR/dataset/images"
    TARGET_IMG = "257.jpg" # 你要分析的那张图
    
    math_sys = MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)
    debug_visualization(math_sys, JSON_PATH, IMAGES_DIR, TARGET_IMG)