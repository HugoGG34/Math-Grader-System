import cv2
import numpy as np
import math
import os
from ultralytics import YOLO

def crop_obb_with_padding(image, box_params, padding_ratio=0.05):
    """
    功能：根据 OBB 参数裁剪并矫正图像，同时增加留白防止切字
    输入：
        image: 原始图片 (cv2 读取)
        box_params: [cx, cy, w, h, rotation_radians]
        padding_ratio: 留白比例 (默认 5%)
    输出：
        矫正后的水平图像
    """
    c_x, c_y, w, h, rot = box_params
    
    # YOLO OBB 输出的是弧度，转换为角度
    angle_deg = math.degrees(rot)
    
    # 逻辑修正：确保文字是横向长条的
    # 如果检测出的框高 > 宽，说明是竖着的（可能旋转了90度），需要交换宽高并修正角度
    if w < h:
        w, h = h, w
        angle_deg -= 90 

    # --- 增加 Padding (留白) ---
    # 扩大裁剪区域，避免字符紧贴边缘导致 OCR 识别失败
    w_padded = w * (1 + padding_ratio * 2) 
    h_padded = h * (1 + padding_ratio * 2)

    # 1. 计算旋转矩阵
    M = cv2.getRotationMatrix2D((c_x, c_y), angle_deg, 1.0)
    
    # 2. 变换整张图 (填充白色背景，适应试卷)
    height, width = image.shape[:2]
    img_rotated = cv2.warpAffine(image, M, (width, height), borderValue=(255,255,255))
    
    # 3. 精确裁剪 (使用 getRectSubPix 支持亚像素剪裁)
    img_cropped = cv2.getRectSubPix(img_rotated, (int(w_padded), int(h_padded)), (c_x, c_y))
    
    return img_cropped

def run_inference_and_crop():
    # ================= 配置区域 =================
    model_path = '/workspace/my_yolo_project/runs/obb/train2/weights/best.pt'      # YOLO-OBB 模型路径
    input_folder = '/workspace/my_yolo_project/divided_data4/test/images'               # 待测试的图片文件夹
    output_folder = '/workspace/inference_crops'          # 结果保存路径
    conf_threshold = 0.4                               # 置信度阈值
    # ===========================================

    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)
    
    # 加载模型
    print(f"正在加载模型: {model_path} ...")
    model = YOLO(model_path)
    
    # 获取文件夹内所有图片
    img_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    print(f"找到 {len(img_files)} 张图片，开始处理...")

    for img_name in img_files:
        img_path = os.path.join(input_folder, img_name)
        original_img = cv2.imread(img_path)
        
        if original_img is None:
            continue

        # 运行推理
        results = model.predict(img_path, save=False, conf=conf_threshold, verbose=False)
        
        if len(results) > 0 and results[0].obb is not None:
            obb_data = results[0].obb
            print(f"图片 {img_name}: 检测到 {len(obb_data)} 个算式")
            
            for i, box in enumerate(obb_data):
                # 获取 [cx, cy, w, h, rotation]
                xywhr = box.xywhr[0].tolist()
                
                # 执行裁剪与矫正
                try:
                    cropped_img = crop_obb_with_padding(original_img, xywhr, padding_ratio=0.1)
                    
                    # 生成文件名: 原文件名_索引.jpg
                    base_name = os.path.splitext(img_name)[0]
                    save_name = f"{base_name}_{i}.jpg"
                    save_path = os.path.join(output_folder, save_name)
                    
                    cv2.imwrite(save_path, cropped_img)
                except Exception as e:
                    print(f"  裁剪出错: {e}")
        else:
            print(f"图片 {img_name}: 未检测到目标")

    print(f"\n处理完成！裁剪后的图片已保存至: {output_folder}")

if __name__ == '__main__':
    run_inference_and_crop()