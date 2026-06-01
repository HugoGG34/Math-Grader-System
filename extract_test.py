import json
import os

def generate_test_json(master_json_path, test_image_dir, output_json_path):
    # 1. 检查输入
    if not os.path.exists(master_json_path):
        print(f"❌ 找不到主 JSON 文件: {master_json_path}")
        return
    if not os.path.exists(test_image_dir):
        print(f"❌ 找不到测试集图片目录: {test_image_dir}")
        return

    print(f"正在读取主 JSON: {os.path.basename(master_json_path)} ...")
    with open(master_json_path, 'r', encoding='utf-8') as f:
        master_data = json.load(f)

    # 2. 获取测试集目录下所有的图片文件名
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG'}
    test_filenames = set()
    
    print(f"正在扫描测试集目录: {test_image_dir} ...")
    for f in os.listdir(test_image_dir):
        if os.path.splitext(f)[1] in valid_exts:
            test_filenames.add(f)
            
    print(f"🖼️  测试集目录中共找到 {len(test_filenames)} 张图片")

    # 3. 筛选 JSON
    test_tasks = []
    matched_count = 0
    
    for task in master_data:
        # 获取 JSON 中的文件名
        # Label Studio 路径通常是 /data/local-files/?d=images/123.jpg
        # 我们只取文件名 123.jpg
        img_path_in_json = task.get('data', {}).get('image', '')
        img_name = os.path.basename(img_path_in_json)
        
        # 兼容之前的 ID 映射逻辑 (以防万一)
        if not img_name and task.get('id') == 651: 
            img_name = "181.jpg"

        # 核心判断：如果这张图在测试集文件夹里，就保留这个 Task
        if img_name in test_filenames:
            test_tasks.append(task)
            matched_count += 1

    # 4. 保存结果
    print(f"正在保存至: {output_json_path}")
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(test_tasks, f, ensure_ascii=False, indent=2)

    print("-" * 40)
    print(f"✅ 生成完成！")
    print(f"📊 测试集 JSON 包含任务数: {len(test_tasks)}")
    print(f"⚠️  目录中有但 JSON 中没找到的图片数: {len(test_filenames) - matched_count}")
    print("-" * 40)

if __name__ == "__main__":
    # === 配置路径 ===
    
    # 1. 你的全量最终版 JSON (Source)
    MASTER_JSON = "/workspace/PaddleOCR/dataset/project-metadata-clean.json"
    
    # 2. 你的 YOLO 测试集图片目录 (Reference)
    TEST_IMG_DIR = "/workspace/my_yolo_project/divided_data4/test/images"
    
    # 3. 输出文件 (Target)
    OUTPUT_JSON = "/workspace/PaddleOCR/dataset/test_set_labels.json"

    generate_test_json(MASTER_JSON, TEST_IMG_DIR, OUTPUT_JSON)