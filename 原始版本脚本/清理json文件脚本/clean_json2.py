import json
import os

def remove_empty_annotations(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"错误: 找不到文件 {input_path}")
        return

    print(f"正在读取: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    total_removed = 0
    total_kept = 0

    # 遍历所有任务
    for task in data:
        for annotation in task.get('annotations', []):
            original_results = annotation.get('result', [])
            clean_results = []
            
            for res in original_results:
                # 检查条件：
                # 1. 必须有 'meta' 字段
                # 2. 'meta' 里必须有 'text'
                # 3. 'text' 列表不能为空且第一个元素不是空字符串
                has_text = False
                if 'meta' in res and 'text' in res['meta']:
                    text_list = res['meta']['text']
                    if isinstance(text_list, list) and len(text_list) > 0:
                        # 确保不是只有空格的字符串
                        if text_list[0].strip(): 
                            has_text = True
                
                if has_text:
                    clean_results.append(res)
                    total_kept += 1
                else:
                    total_removed += 1
                    # 只有当它是 rectanglelabels 类型时才打印警告，避免打印无关元数据
                    if res.get('type') == 'rectanglelabels':
                        # 调试信息：看看删掉了什么
                        # print(f"  [删除] ID: {task['id']} 的一个空框") 
                        pass

            # 用过滤后的列表替换原列表
            annotation['result'] = clean_results

    # 保存结果
    print(f"正在保存到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("-" * 30)
    print(f"处理完成！")
    print(f"✅ 保留有效标注: {total_kept}")
    print(f"🗑️ 删除空框/无效标注: {total_removed}")

if __name__ == "__main__":
    # 使用你刚才那个已经清洗过符号的 json
    INPUT_JSON = "/workspace/PaddleOCR/dataset/project-metadata-final.json"
    
    # 输出最终完美的 json
    OUTPUT_JSON = "/workspace/PaddleOCR/dataset/project-metadata-final-v1.json"

    remove_empty_annotations(INPUT_JSON, OUTPUT_JSON)