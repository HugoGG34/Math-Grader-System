import json
import os

def get_text(res):
    """安全获取文本"""
    if 'meta' in res and 'text' in res['meta']:
        t_list = res['meta']['text']
        if isinstance(t_list, list) and len(t_list) > 0:
            return str(t_list[0]).strip()
    return ""

def merge_and_clean_annotations(input_path, output_path):
    if not os.path.exists(input_path):
        print(f"找不到文件: {input_path}")
        return

    print(f"正在读取: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    stats = {
        'tasks_processed': 0,
        'annotations_dropped': 0, # 丢弃的多余标注版本
        'items_dropped': 0,       # 丢弃的重复/空框
        'items_kept': 0
    }

    for task in data:
        stats['tasks_processed'] += 1
        
        # 1. 提取该图片下所有标注版本的所有结果
        all_results = []
        annotations = task.get('annotations', [])
        
        if len(annotations) > 1:
            stats['annotations_dropped'] += (len(annotations) - 1)
        
        for ann in annotations:
            all_results.extend(ann.get('result', []))

        # 2. 全局去重 (Task 级别)
        unique_results = []
        seen_texts = set()

        for res in all_results:
            # 提取文本
            text = get_text(res)
            
            # A. 去空
            if not text:
                stats['items_dropped'] += 1
                continue
                
            # B. 去重 (只要这个文本在这个 Task 里出现过，不管是哪个版本，都视为重复)
            if text in seen_texts:
                stats['items_dropped'] += 1
                continue
            
            # C. 保留
            seen_texts.add(text)
            unique_results.append(res)
            stats['items_kept'] += 1

        # 3. 重构 Task，只保留一个 Annotation
        if len(annotations) > 0:
            #以此 Task 的第一个 annotation 为模板
            final_annotation = annotations[0]
            # 覆盖其 result 为清洗后的唯一列表
            final_annotation['result'] = unique_results
            # 强制 Task 只包含这一个标注
            task['annotations'] = [final_annotation]
        else:
            # 如果原本就没有标注，保持空
            task['annotations'] = []

    print(f"正在保存到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("\n" + "="*30)
    print("🧹 任务级合并去重完成！")
    print(f"🖼️  处理图片数: {stats['tasks_processed']}")
    print(f"🗑️  丢弃多余标注版本: {stats['annotations_dropped']} (这就是导致重复的元凶)")
    print(f"✂️  丢弃重复/空框: {stats['items_dropped']}")
    print(f"✅  最终保留框数: {stats['items_kept']}")
    print("="*30)

if __name__ == "__main__":
    # 输入：用你之前的 clean 版本
    INPUT_JSON = "/workspace/PaddleOCR/dataset/test_set_labels.json"
    
    # 输出：这是真正的最终版
    OUTPUT_JSON = "/workspace/PaddleOCR/dataset/test_set_labels-final.json"

    merge_and_clean_annotations(INPUT_JSON, OUTPUT_JSON)