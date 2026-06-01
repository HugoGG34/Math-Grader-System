import os
import json
import cv2
import numpy as np
import shutil
from pathlib import Path
from tqdm import tqdm

def crop_and_rectify(img, box_points):
    """ 透视变换矫正 (复用之前的逻辑) """
    box_points = np.array(box_points, dtype="float32")
    rect = cv2.minAreaRect(box_points)
    center, (w, h), angle = rect

    if w < h:
        w, h = h, w
        angle += 90

    # 适当外扩一点点，防止字被切掉
    padding = 0.05 
    w_pad = w * (1 + padding)
    h_pad = h * (1 + padding * 2)

    rect_ordered = np.zeros((4, 2), dtype="float32")
    s = box_points.sum(axis=1)
    rect_ordered[0] = box_points[np.argmin(s)]
    rect_ordered[2] = box_points[np.argmax(s)]
    diff = np.diff(box_points, axis=1)
    rect_ordered[1] = box_points[np.argmin(diff)]
    rect_ordered[3] = box_points[np.argmax(diff)]

    dst_pts = np.array([
        [0, 0],
        [w_pad - 1, 0],
        [w_pad - 1, h_pad - 1],
        [0, h_pad - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect_ordered, dst_pts)
    warped = cv2.warpPerspective(img, M, (int(w_pad), int(h_pad)))
    return warped

def align_dataset(yolo_base_dir, json_path, output_base_dir):
    # 1. 准备目录结构
    sets = ['train', 'val', 'test']
    yolo_dirs = {s: os.path.join(yolo_base_dir, s, 'images') for s in sets}
    
    # PaddleOCR 数据集输出目录
    if os.path.exists(output_base_dir):
        print(f"⚠️ 警告: 输出目录 {output_base_dir} 已存在，将被清理...")
        shutil.rmtree(output_base_dir)
    
    for s in sets:
        os.makedirs(os.path.join(output_base_dir, s, 'crops'), exist_ok=True)

    # 2. 读取原始标注 JSON (Source of Truth)
    print(f"📖 读取标注文件: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    
    # 建立映射: filename -> annotation_list
    # 注意：这里需要处理文件名匹配问题，JSON 里可能是 /data/.../123.jpg
    ann_map = {}
    for task in json_data:
        full_path = task.get('data', {}).get('image', '')
        fname = os.path.basename(full_path)
        
        # 兼容逻辑
        if not fname and task.get('id') == 651: fname = "181.jpg"
        
        if fname:
            ann_map[fname] = task

    # 3. 遍历 YOLO 文件夹并生成数据
    print("🚀 开始处理...")
    
    for split_name in sets:
        image_dir = yolo_dirs[split_name]
        label_file_path = os.path.join(output_base_dir, f"{split_name}_list.txt")
        crop_save_dir = os.path.join(output_base_dir, split_name, 'crops')
        
        if not os.path.exists(image_dir):
            print(f"⚠️ 跳过 {split_name} (目录不存在: {image_dir})")
            continue

        valid_images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        print(f"📂 正在处理 {split_name} 集: 包含 {len(valid_images)} 张原始大图")

        with open(label_file_path, 'w', encoding='utf-8') as txt_f:
            count = 0
            for img_name in tqdm(valid_images):
                if img_name not in ann_map:
                    # 这种情况理论上不该发生，除非 YOLO 数据集里混进了 JSON 里没有的图
                    continue
                
                # 读取原图
                src_img_path = os.path.join(image_dir, img_name)
                img = cv2.imread(src_img_path)
                if img is None: continue
                h_img, w_img = img.shape[:2]

                task = ann_map[img_name]
                
                # 遍历该图下的所有算式
                for i, ann in enumerate(task.get('annotations', [])):
                    for res in ann.get('result', []):
                        if res['type'] == 'rectanglelabels':
                            # 获取文本
                            text_list = res.get('meta', {}).get('text', [])
                            if not text_list: continue
                            label = text_list[0]
                            
                            # 简单的去干扰清洗 (保留原本的逻辑)
                            label = label.replace(" ", "")
                            if not label: continue

                            # 获取坐标并转换
                            val = res['value']
                            # Label Studio 坐标是百分比 xywh, 且可能有 rotation
                            x = val['x'] / 100 * w_img
                            y = val['y'] / 100 * h_img
                            w = val['width'] / 100 * w_img
                            h = val['height'] / 100 * h_img
                            rotation = val.get('rotation', 0)

                            # 将 xywhr 转换为 4点坐标 (poly)
                            rect = ((x + w/2, y + h/2), (w, h), rotation)
                            box = cv2.boxPoints(rect)
                            box = np.int0(box)

                            # 裁剪矫正
                            try:
                                crop = crop_and_rectify(img, box)
                                
                                # 保存小图
                                # 文件名格式: 原图名_索引.jpg
                                crop_name = f"{os.path.splitext(img_name)[0]}_{count}.jpg"
                                crop_path = os.path.join(crop_save_dir, crop_name)
                                cv2.imwrite(crop_path, crop)
                                
                                # 写入标签: 相对路径 标签
                                # 例如: train/crops/123_0.jpg 1+1=2
                                relative_path = f"{split_name}/crops/{crop_name}"
                                txt_f.write(f"{relative_path}\t{label}\n")
                                count += 1
                            except Exception as e:
                                print(f"裁剪失败: {img_name} - {e}")

        print(f"✅ {split_name} 处理完成，生成 {count} 个样本。")

if __name__ == "__main__":
    # === 配置路径 ===
    
    # 1. YOLO 数据集根目录 (包含 train/val/test)
    YOLO_DATA_ROOT = "/workspace/my_yolo_project/divided_data1"
    
    # 2. 原始清洗后的 JSON (Source of Truth)
    # 请务必使用你之前生成的最终版 JSON，保证数据最干净
    JSON_PATH = "/workspace/PaddleOCR/dataset/project-metadata-clean.json"
    
    # 3. 输出 PaddleOCR 数据集的位置
    OUTPUT_DIR = "/workspace/PaddleOCR/dataset/paddle_aligned"

    align_dataset(YOLO_DATA_ROOT, JSON_PATH, OUTPUT_DIR)