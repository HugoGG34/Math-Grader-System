import json
import os

def clean_text_content(text):
    """
    对单个字符串进行清洗：
    1. 各种乘号 (×, x, X, ∗, ＊) -> *
    2. 各种除号 (÷) -> /
    3. 千分位逗号 (1,800) -> 1800
    4. 去除所有空格
    """
    if not isinstance(text, str):
        return text
    
    # === 1. 替换乘号 ===
    # 注意：这里直接复制了你日志中的那个特殊星号 "∗"
    # 同时也加上了全角星号 "＊" 以防万一
    text = text.replace("×", "*").replace("x", "*").replace("X", "*")
    text = text.replace("∗", "*").replace("＊", "*") 
    
    # === 2. 替换除号 ===
    text = text.replace("÷", "/")
    
    # === 3. 去除逗号 ===
    text = text.replace(",", "")
    
    # === 4. 去除空格 ===
    text = text.replace(" ", "")
    
    return text

def process_label_studio_json(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"错误: 找不到文件 {input_path}")
        return

    print(f"正在读取: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    count_modified = 0

    for task in data:
        for annotation in task.get('annotations', []):
            for result in annotation.get('result', []):
                if 'meta' in result and 'text' in result['meta']:
                    original_texts = result['meta']['text']
                    
                    if isinstance(original_texts, list):
                        new_texts = []
                        is_changed = False
                        
                        for t in original_texts:
                            cleaned_t = clean_text_content(t)
                            new_texts.append(cleaned_t)
                            
                            if t != cleaned_t:
                                is_changed = True
                                # 打印修改日志
                                print(f"  [修改] '{t}' -> '{cleaned_t}'")
                        
                        if is_changed:
                            result['meta']['text'] = new_texts
                            count_modified += 1

    print(f"正在保存到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("-" * 30)
    print(f"处理完成！共修改了 {count_modified} 处文本。")

if __name__ == "__main__":
    # 配置路径
    INPUT_JSON = "/workspace/PaddleOCR/dataset/project-metadata-final.json"
    OUTPUT_JSON = "/workspace/PaddleOCR/dataset/project-metadata-clean.json"

    process_label_studio_json(INPUT_JSON, OUTPUT_JSON)