import json
import os

def find_image_data(json_path, target_filename):
    # 1. 检查文件是否存在
    if not os.path.exists(json_path):
        print(f"错误: 找不到文件 {json_path}")
        return

    print(f"正在读取 {json_path} ...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    found_task = None
    
    # 2. 遍历查找
    print(f"正在搜索 {target_filename} ...")
    for task in data:
        # 获取图片路径字段，通常在 data -> image
        # 路径可能是 "/data/upload/1/292.jpg" 或直接 "292.jpg"
        image_path = task.get('data', {}).get('image', '')
        
        # 判断路径结尾是否匹配，或者路径中是否包含该文件名
        if image_path.endswith(target_filename) or f"/{target_filename}" in image_path:
            found_task = task
            break
    
    # 3. 输出结果
    if found_task:
        print("\n" + "="*30)
        print(f"✅ 找到图片: {target_filename}")
        print(f"Task ID: {found_task.get('id')}")
        print(f"原始路径: {found_task.get('data', {}).get('image')}")
        print("="*30)
        
        # 打印简要信息：包含的算式
        print("包含的算式标注 (Ground Truth):")
        annotations = found_task.get('annotations', [])
        count = 0
        for ann in annotations:
            for res in ann.get('result', []):
                if res['type'] == 'rectanglelabels':
                    # 提取文本
                    text_list = res.get('meta', {}).get('text', [])
                    text = text_list[0] if text_list else "[无文本]"
                    
                    # 提取坐标
                    val = res.get('value', {})
                    x, y, w, h = val.get('x'), val.get('y'), val.get('width'), val.get('height')
                    
                    print(f"  {count+1}. {text:<15} (x={x:.1f}%, y={y:.1f}%)")
                    count += 1
        
        if count == 0:
            print("  [警告] 该图片没有包含任何矩形标注！")

        # 4. 单独保存该图片的数据
        output_filename = f"extracted_{target_filename.replace('.', '_')}.json"
        with open(output_filename, 'w', encoding='utf-8') as out_f:
            json.dump(found_task, out_f, ensure_ascii=False, indent=2)
        print(f"\n详细 JSON 数据已保存为: {output_filename}")
        
    else:
        print(f"\n❌ 未在 JSON 中找到图片: {target_filename}")
        print("请检查文件名是否正确，或者 JSON 文件是否包含该图片。")

if __name__ == "__main__":
    # === 配置 ===
    # 你的大 JSON 文件路径 (建议使用清洗后的 clean 版本)
    JSON_FILE = "/workspace/PaddleOCR/dataset/project-metadata.json"
    
    # 你想查找的图片文件名
    TARGET_IMG = "179.jpg"
    
    find_image_data(JSON_FILE, TARGET_IMG)