import os

def load_dict(dict_path):
    if not os.path.exists(dict_path):
        print(f"❌ 字典文件不存在: {dict_path}")
        return set()
    with open(dict_path, 'r', encoding='utf-8') as f:
        # 读取字典，去除换行符
        valid_chars = set(line.strip() for line in f.readlines())
    # 确保基础符号也在（防止字典本身不全导致误报）
    # 如果你希望严格按照字典来，可以注释掉下面这行 update
    # valid_chars.update(['*', '-', '/', '.', '(', ')', '=', '+']) 
    return valid_chars

def scan_file(file_path, valid_chars):
    if not os.path.exists(file_path):
        print(f"⚠️ 文件跳过 (不存在): {file_path}")
        return

    print(f"\n🔍 正在扫描: {os.path.basename(file_path)}")
    print("-" * 50)

    issues_found = 0
    format_errors = 0
    total_lines = 0

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        total_lines = len(lines)

    for i, line in enumerate(lines):
        line = line.strip()
        if not line: continue

        # 1. 检查格式 (是否包含 tab)
        parts = line.split('\t', 1)
        if len(parts) < 2:
            print(f"  [行 {i+1}] ❌ 格式错误 (缺少 tab 分隔符): {line}")
            format_errors += 1
            continue

        label = parts[1]
        
        # 2. 检查非法字符
        unknown_chars_in_line = []
        for char in label:
            if char not in valid_chars:
                unknown_chars_in_line.append(char)
        
        # 3. 报告问题
        if unknown_chars_in_line:
            # 去重展示，避免一行里有多个空格显示多次
            unique_chars = sorted(list(set(unknown_chars_in_line)))
            chars_str = ", ".join([f"'{c}'" for c in unique_chars])
            print(f"  [行 {i+1}] ⚠️ 非法字符: {chars_str} | 原文: {label}")
            issues_found += 1

    print("-" * 50)
    print(f"📊 统计结果: {os.path.basename(file_path)}")
    print(f"   总行数: {total_lines}")
    print(f"   格式错误行: {format_errors}")
    print(f"   含非法字符行: {issues_found}")
    
    if issues_found == 0 and format_errors == 0:
        print("✅ 完美！该文件无需清洗。")
    else:
        print("❌ 建议运行清洗脚本进行修复。")

if __name__ == "__main__":
    # === 配置路径 ===
    base_dir = '/workspace/PaddleOCR/dataset/paddle_aligned'
    dict_file = '/workspace/my_project/models/keys.txt'

    # 1. 加载字典
    print(f"📖 正在加载字典: {dict_file}")
    allowed_chars = load_dict(dict_file)
    print(f"   字典包含字符数: {len(allowed_chars)}")

    # 2. 依次扫描
    datasets = ['rec_train.txt', 'rec_val.txt', 'rec_test.txt']
    
    for ds in datasets:
        scan_file(os.path.join(base_dir, ds), allowed_chars)