import os

# 1. 定义“手术方案”：把左边的坏字符变成右边的好字符
CHAR_MAP = {
    '−': '-',   # 修复特殊减号
    '。': '.',   # 修复句号当小数点
    '（': '(',   # 修复全角左括号
    '）': ')',   # 修复全角右括号
    ' ': '',    # 删除空格
    '　': '',   # 删除全角空格
}

def fix_file(file_path, dict_path):
    if not os.path.exists(file_path):
        return

    # 读取字典用于最终校验
    with open(dict_path, 'r', encoding='utf-8') as f:
        valid_chars = set(line.strip() for line in f.readlines())
    
    # 确保字典里包含基础符号，否则修复也没用
    # 如果你的字典里没有 '(', ')', '.', '-'，请务必先添加！
    
    print(f"🔧 正在修复: {os.path.basename(file_path)} ...")
    
    new_lines = []
    fixed_count = 0
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line: continue
        
        # 切分路径和标签
        parts = line.split('\t', 1)
        if len(parts) < 2: continue
        
        path, label = parts
        original_label = label
        
        # === 步骤 1: 应用映射表 (治病) ===
        for bad, good in CHAR_MAP.items():
            label = label.replace(bad, good)
            
        # === 步骤 2: 最终过滤 (排毒) ===
        # 如果还有不在字典里的字符，直接丢弃
        clean_label_chars = []
        for char in label:
            if char in valid_chars:
                clean_label_chars.append(char)
            else:
                # 只是为了调试，可以不打印
                # print(f"  剔除无法修复字符: '{char}'") 
                pass
                
        final_label = "".join(clean_label_chars)
        
        # 统计是否发生了变化
        if final_label != original_label:
            fixed_count += 1
            
        # 只有非空才保留
        if final_label:
            new_lines.append(f"{path}\t{final_label}\n")

    # 覆盖保存
    with open(file_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
        
    print(f"✅ 修复完成！修正了 {fixed_count} 行。")
    print(f"   剩余行数: {len(new_lines)}")
    print("-" * 30)

if __name__ == "__main__":
    base_dir = '/workspace/PaddleOCR/dataset/paddle_aligned'
    dict_file = '/workspace/my_project/models/keys.txt'

    # 依次修复
    fix_file(os.path.join(base_dir, 'rec_train.txt'), dict_file)
    fix_file(os.path.join(base_dir, 'rec_val.txt'), dict_file)
    # test集虽然没报错，但跑一下以防万一
    fix_file(os.path.join(base_dir, 'rec_test.txt'), dict_file)