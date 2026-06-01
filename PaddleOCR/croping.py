import json
import cv2
import os
import numpy as np

def prepare_rec_dataset(input_label_file, output_img_dir, output_label_file):
    """
    功能：根据 Det 格式的标注文件，裁剪出小图，生成 Rec 格式的标注文件
    """
    if not os.path.exists(output_img_dir):
        os.makedirs(output_img_dir)

    print(f"开始处理: {input_label_file}")
    
    success_count = 0
    
    with open(output_label_file, 'w', encoding='utf-8') as out_f:
        with open(input_label_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            
            for line in lines:
                try:
                    # 解析每一行: path \t json_str
                    parts = line.strip().split('\t')
                    if len(parts) < 2: continue
                    
                    img_path = parts[0]
                    label_json = json.loads(parts[1])
                    
                    if not os.path.exists(img_path):
                        print(f"警告: 图片不存在 {img_path}")
                        continue
                        
                    # 读取原图
                    img = cv2.imread(img_path)
                    if img is None: continue
                    
                    for i, ann in enumerate(label_json):
                        text = ann['transcription']
                        points = np.array(ann['points'], dtype=np.float32)
                        
                        # --- 核心：透视变换/裁剪 ---
                        # 计算最小外接矩形 (W, H)
                        # 这里简单处理：使用透视变换将倾斜的框拉正
                        # PaddleOCR 标注的顺序是 [左上, 右上, 右下, 左下]
                        
                        # 计算宽和高
                        width = int(max(np.linalg.norm(points[0] - points[1]), 
                                        np.linalg.norm(points[2] - points[3])))
                        height = int(max(np.linalg.norm(points[0] - points[3]), 
                                         np.linalg.norm(points[1] - points[2])))
                        
                        # 变换后的目标坐标
                        pts_std = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
                        M = cv2.getPerspectiveTransform(points, pts_std)
                        dst_img = cv2.warpPerspective(img, M, (width, height))
                        
                        # 生成小图文件名
                        # 格式: 原文件名_索引.jpg
                        base_name = os.path.splitext(os.path.basename(img_path))[0]
                        crop_name = f"{base_name}_{i}.jpg"
                        save_path = os.path.join(output_img_dir, crop_name)
                        
                        # 保存小图
                        cv2.imwrite(save_path, dst_img)
                        
                        # 写入新的标签文件
                        # 格式: crop_images/xxx.jpg \t 1+1=2
                        # 注意：这里写入相对 output_label_file 的路径，或者相对 dataset root 的路径
                        # 这里我们只写文件名，配置 yml 时把 data_dir 指向 output_img_dir 即可
                        out_f.write(f"{crop_name}\t{text}\n")
                        success_count += 1
                        
                except Exception as e:
                    print(f"处理行出错: {e}")

    print(f"处理完成！生成了 {success_count} 张训练用小图。")
    print(f"小图目录: {output_img_dir}")
    print(f"标签文件: {output_label_file}")

if __name__ == '__main__':
    # 配置你的路径
    input_txt = '/workspace/PaddleOCR/dataset/rec_train_label.txt' # 刚才生成的那个文件
    
    # 输出的裁剪图存放位置
    out_dir = '/workspace/PaddleOCR/dataset/rec_crop_images'
    
    # 输出的最终 Rec 训练标签
    out_txt = '/workspace/PaddleOCR/dataset/rec_gt.txt'
    
    prepare_rec_dataset(input_txt, out_dir, out_txt)