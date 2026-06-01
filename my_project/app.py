import streamlit as st
import cv2
import numpy as np
import os
import pandas as pd
from core_logic import MathGraderSystem


st.set_page_config(page_title="AI 作业批改系统", layout="wide")

# 模型路径 (请确保这些文件存在)
YOLO_PATH = "models/best.pt"  
OCR_DIR = "models/ocr_inference"
DICT_PATH = "models/keys.txt"

# 缓存模型加载
@st.cache_resource
def load_model():
    if not os.path.exists(YOLO_PATH):
        st.error(f"找不到 YOLO 模型: {YOLO_PATH}")
        return None
    return MathGraderSystem(YOLO_PATH, OCR_DIR, DICT_PATH)

st.title("📝 AI 智能作业批改系统")

# 加载模型
with st.spinner("正在初始化 AI 模型..."):
    grader = load_model()

if grader is None:
    st.stop()

# 文件上传
uploaded_file = st.file_uploader("请上传图片", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    # 转为 OpenCV 格式
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    frame = cv2.imdecode(file_bytes, 1)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("原始图片")
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_container_width=True)

    if st.button("开始批改", type="primary"):
        with st.spinner("正在分析算式..."):
            items = grader.detect_and_grade(frame)
            
            display_img = frame.copy()
            correct_count = 0
            results_data = []

            for item in items:
                text = item['text']
                is_correct = item['is_correct']
                points = item['points']
                val = item['correct_ans'] # SymPy 对象

                # --- 这里的逻辑与你提供的 main.py 完全一致 ---
                if "." in text:
                    # 如果题目里有小数点（如 1.5+2=），答案强制转小数格式 (去掉末尾多余0)
                    ans_str = f"{float(val):g}"
                else:
                    # 否则保持 SymPy 原样 (如 10/2 -> 5, 3/2 -> 3/2)
                    ans_str = str(val)
                # -----------------------------------------------

                # 绘图颜色与标签
                if is_correct:
                    correct_count += 1
                    color = (0, 255, 0) # 绿
                    label = text
                else:
                    color = (0, 0, 255) # 红
                    label = f"{text} X Ans:{ans_str}"

                # 画框
                pts = points.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(display_img, [pts], isClosed=True, color=color, thickness=3)

                # 表格数据
                results_data.append({
                    "识别算式": text,
                    "判分结果": "✅ 正确" if is_correct else "❌ 错误",
                    "正确答案": ans_str if not is_correct else "-"
                })

            total = len(items)
            score = int(correct_count/total*100) if total > 0 else 0

        with col2:
            st.subheader("批改结果")
            st.image(cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB), use_container_width=True)
        
        st.divider()
        st.subheader(f"📊 评分: {score} 分")
        
        if results_data:
            df = pd.DataFrame(results_data)
            def highlight_correct(val):
                color = 'green' if '✅' in val else 'red' if '❌' in val else 'black'
                return f'color: {color}'
            st.dataframe(df.style.map(highlight_correct, subset=['判分结果']), use_container_width=True)
        else:
            st.warning("未检测到有效算式")