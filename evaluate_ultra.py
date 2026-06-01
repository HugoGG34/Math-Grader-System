import json
import os
import cv2
import numpy as np
import re
import matplotlib.pyplot as plt
from sympy import sympify, simplify
from datetime import datetime

# 导入你的主类
try:
    from main import MathGraderSystem
except ImportError:
    print("❌ 错误: 未找到 math_grader.py，请确保它在当前目录下。")
    exit()

# ==========================================
# 1. 核心工具函数
# ==========================================
def clean_text_standard(text):
    """文本清洗：统一符号、去空格、去逗号"""
    if not isinstance(text, str): return ""
    text = text.replace("×", "*").replace("x", "*").replace("X", "*").replace("∗", "*").replace("＊", "*")
    text = text.replace("÷", "/")
    text = text.replace(",", "").replace(" ", "")
    return text

def is_valid_equation(text):
    """正则过滤：必须包含等号且符合二元运算结构"""
    if "=" not in text: return False
    pattern = r'[\d\)]\s*[\+\-\*\/]\s*[\d\(]'
    return bool(re.search(pattern, text.split('=')[0]))

def compute_iou(box1, box2):
    """计算 IoU"""
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0: return 0
    union = (box1[2]-box1[0])*(box1[3]-box1[1]) + (box2[2]-box2[0])*(box2[3]-box2[1]) - inter
    return inter / union

def get_math_truth(text):
    """获取算式数学真值"""
    try:
        lhs, rhs = text.split("=")
        return simplify(sympify(lhs, rational=True) - sympify(rhs, rational=True)) == 0
    except:
        return None

# ==========================================
# 2. 绘图与报告保存
# ==========================================
def save_performance_report(stats, output_txt="performance_report.txt"):
    """计算指标并保存纯文本报告"""
    
    # 防止除零错误
    def safe_div(a, b): return a / b if b > 0 else 0

    # 计算核心指标
    tp, fp, fn = stats['tp'], stats['fp'], stats['fn']
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    
    ocr_acc = safe_div(stats['ocr_correct'], tp)
    logic_acc = safe_div(stats['logic_correct'], tp)

    # 生成报告内容
    report = []
    report.append("=" * 50)
    report.append(f"🏆  MATH GRADER SYSTEM - 性能评估报告")
    report.append(f"📅  评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 50)
    
    report.append(f"\n[1] 数据集概况")
    report.append(f"    - 图片总数: {stats['images_count']}")
    report.append(f"    - 有效真值(GT): {stats['gt_total']}")
    report.append(f"    - 系统预测(Pred): {stats['pred_total']}")
    
    report.append(f"\n[2] 检测性能 (Detection)")
    report.append(f"    - Precision (查准率): {precision:.2%}  (误检 FP: {fp})")
    report.append(f"    - Recall    (查全率): {recall:.2%}     (漏检 FN: {fn})")
    report.append(f"    - F1 Score  (综合分): {f1:.4f}")
    
    report.append(f"\n[3] 识别与判分 (End-to-End)")
    report.append(f"    - OCR Accuracy (文本全对): {ocr_acc:.2%} ({stats['ocr_correct']}/{tp})")
    report.append(f"    - Grading Acc  (判分正确): {logic_acc:.2%} ({stats['logic_correct']}/{tp})")
    
    report.append("\n" + "=" * 50)

    # 1. 打印到控制台
    print("\n".join(report))
    
    # 2. 保存到 TXT 文件
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"\n📄 文本报告已保存至: {output_txt}")

    return precision, recall, f1, ocr_acc, logic_acc

def plot_charts(stats, metrics_tuple, save_path="eval_charts.png"):
    """绘制并保存可视化图表"""
    precision, recall, f1, ocr_acc, logic_acc = metrics_tuple
    tp, fp, fn = stats['tp'], stats['fp'], stats['fn']

    plt.figure(figsize=(12, 6))
    plt.suptitle('Model Performance Summary', fontsize=14, fontweight='bold')

    # 子图1: 检测指标
    plt.subplot(1, 2, 1)
    names = ['Precision', 'Recall', 'F1']
    values = [precision, recall, f1]
    colors = ['#66BB6A', '#42A5F5', '#FFCA28']
    bars = plt.bar(names, values, color=colors, alpha=0.8)
    plt.ylim(0, 1.15)
    plt.title('Detection Metrics')
    for bar in bars:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                 f'{bar.get_height():.2%}', ha='center', va='bottom')

    # 子图2: 端到端指标
    plt.subplot(1, 2, 2)
    names_biz = ['OCR Acc', 'Grading Acc']
    values_biz = [ocr_acc, logic_acc]
    colors_biz = ['#AB47BC', '#26C6DA']
    bars2 = plt.bar(names_biz, values_biz, color=colors_biz, alpha=0.8)
    plt.ylim(0, 1.15)
    plt.title('Recognition & Logic Metrics')
    for bar in bars2:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                 f'{bar.get_height():.2%}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"📊 可视化图表已保存至: {save_path}")

# ==========================================
# 3. 主程序逻辑
# ==========================================
def evaluate_system(system, json_path, images_dir):
    print(f"🚀 正在读取数据: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 初始化统计字典
    stats = {
        'tp': 0, 'fp': 0, 'fn': 0, 
        'ocr_correct': 0, 'logic_correct': 0, 
        'gt_total': 0, 'pred_total': 0,
        'images_count': 0
    }

    print(f"{'Image':<12} | {'Result':<6} | {'GT Text':<20} | {'Pred Text':<20}")
    print("-" * 70)

    for task in data:
        img_name = os.path.basename(task.get('data', {}).get('image', ''))
        # 兼容逻辑
        if not img_name and task.get('id') == 651: img_name = "181.jpg"
        
        full_path = os.path.join(images_dir, img_name)
        if not os.path.exists(full_path): continue
        
        stats['images_count'] += 1

        # A. 系统预测
        frame = cv2.imread(full_path)
        h, w = frame.shape[:2]
        predictions = system.detect_and_grade(frame)
        stats['pred_total'] += len(predictions)

        # B. 提取 GT
        gt_boxes = []
        for ann in task.get('annotations', []):
            for res in ann.get('result', []):
                if res['type'] == 'rectanglelabels':
                    raw_txt = res.get('meta', {}).get('text', [""])[0]
                    clean_txt = clean_text_standard(raw_txt)
                    
                    if not is_valid_equation(clean_txt): continue
                    
                    val = res['value']
                    box = [val['x']/100*w, val['y']/100*h, (val['x']+val['width'])/100*w, (val['y']+val['height'])/100*h]
                    
                    gt_boxes.append({
                        'box': box, 'text': clean_txt, 
                        'is_correct': get_math_truth(clean_txt), 'matched': False
                    })
        stats['gt_total'] += len(gt_boxes)

        # C. 匹配 (Pred -> GT)
        for pred in predictions:
            p_pts = pred['points']
            p_box = [p_pts[:,0].min(), p_pts[:,1].min(), p_pts[:,0].max(), p_pts[:,1].max()]
            p_text = clean_text_standard(pred['text'])
            
            best_iou, best_idx = 0, -1
            for i, gt in enumerate(gt_boxes):
                if not gt['matched']:
                    iou = compute_iou(p_box, gt['box'])
                    if iou > best_iou: best_iou, best_idx = iou, i

            if best_iou > 0.45:
                stats['tp'] += 1
                gt = gt_boxes[best_idx]
                gt['matched'] = True
                
                ocr_ok = (gt['text'] == p_text)
                logic_ok = (pred['is_correct'] == gt['is_correct']) and (gt['is_correct'] is not None)
                
                if ocr_ok: stats['ocr_correct'] += 1
                if logic_ok: stats['logic_correct'] += 1
                
                print(f"{img_name[:12]:<12} | {'TP':<6} | {gt['text']:<20} | {p_text:<20}")
            else:
                stats['fp'] += 1
                if len(p_text) > 3: # 只打印非干扰项的误检
                    print(f"{img_name[:12]:<12} | {'FP':<6} | {'(None)':<20} | {p_text:<20}")

        # D. 统计漏检
        for gt in gt_boxes:
            if not gt['matched']:
                stats['fn'] += 1
                print(f"{img_name[:12]:<12} | {'FN ❌':<6} | {gt['text']:<20} | {'(Missed)':<20}")

    # E. 保存结果
    metrics = save_performance_report(stats) # 保存 TXT
    plot_charts(stats, metrics)             # 保存 PNG

if __name__ == "__main__":
    # === 配置路径 ===
    YOLO_PATH = "/workspace/my_yolo_project/runs/obb/train2/weights/best.pt"
    OCR_DIR = "/workspace/PaddleOCR/inference/math_rec"
    DICT_PATH = "/workspace/PaddleOCR/ppocr/utils/dict/my_dict.txt"
    
    # 请确保使用去重合并后的 JSON
    JSON_PATH = "/workspace/PaddleOCR/dataset/test_set_labels-final.json"
    IMAGES_DIR = "/workspace/PaddleOCR/dataset/images"

    # 运行
    system = MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)
    evaluate_system(system, JSON_PATH, IMAGES_DIR)