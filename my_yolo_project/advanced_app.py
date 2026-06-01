#在终端打  streamlit run /workspace/my_yolo_project/advanced_app.py --server.port 8501

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import time
import pandas as pd
import os
import torch

# ================= 页面配置 =================
st.set_page_config(page_title="YOLO智能检测平台", layout="wide")

# ================= 侧边栏：配置区域 =================
with st.sidebar:
    st.header("⚙️ 模型配置")
    
    # 1. 模型选择
    model_version = st.selectbox(
        "选择模型版本",
        ["Best Model (FP32)", "Quantized Model (FP16)", "Quantized Model (INT8)"],
        index=0
    )
    
    # 基础路径
    base_weights_dir = '/workspace/my_yolo_project/runs/detect/train2/weights/'
    
    # 根据选择设置具体文件名
    if model_version == "Best Model (FP32)":
        model_filename = 'best.pt'
    elif model_version == "Quantized Model (FP16)":
        model_filename = 'TensorRT_FP16.engine' 
    elif model_version == "Quantized Model (INT8)":
        model_filename = 'TensorRT_INT8.engine' 
        
    model_path = os.path.join(base_weights_dir, model_filename)

    # 2. 参数调节
    conf_thres = st.slider("置信度阈值 (Confidence)", 0.0, 1.0, 0.25)
    iou_thres = st.slider("IoU 阈值", 0.0, 1.0, 0.45)
    
    st.markdown("---")
    st.markdown("Developed by YOLO Lab")

# ================= 主页面 =================
st.title("🚀 YOLO11 目标检测与性能分析系统")

# 检查文件是否存在
if not os.path.exists(model_path):
    st.error(f"❌ 找不到模型文件: {model_path}")
    st.info("请在终端使用 'mv best.engine TensorRT_FP16.engine' 等命令重命名你的模型文件。")
    st.stop()

# 定义加载函数
@st.cache_resource
def load_yolo_model(path):
    print(f"🔄 正在加载模型: {path}")
    try:
        return YOLO(path, task='detect') 
    except Exception as e:
        print(f"加载失败: {e}")
        return None


try:
    model = load_yolo_model(model_path)
    if model is None:
        st.error("模型加载失败 (return None)，请检查路径或文件是否损坏。")
        st.stop()
    st.success(f"✅ 模型加载成功: {model_version}")
except Exception as e:
    st.error(f"模型加载发生错误: {e}")
    st.stop()
# ---------------------------------------------------------

# 文件上传
uploaded_file = st.file_uploader("请上传图片进行测试", type=['jpg', 'jpeg', 'png'])

# 布局
col1, col2 = st.columns(2)

if uploaded_file is not None:
    # 打开图片
    image = Image.open(uploaded_file)
    
    with col1:
        st.subheader("原始图片")
        st.image(image, use_container_width=True)

    if st.button("🔍 开始智能分析", type="primary"):
        
        # --- 推理 ---
        start_time = time.time()
        # device=0 强制使用 GPU
        results = model.predict(image, conf=conf_thres, iou=iou_thres, device=0)
        end_time = time.time()
        inference_time = (end_time - start_time) * 1000
        # -----------

        # 结果处理
        res = results[0]
        res_img = res.plot()[:, :, ::-1] # BGR -> RGB
        
        boxes = res.boxes
        cls_ids = boxes.cls.cpu().numpy()
        names = res.names
        
        class_counts = {}
        for cls_id in cls_ids:
            name = names[int(cls_id)]
            class_counts[name] = class_counts.get(name, 0) + 1

        with col2:
            st.subheader("检测结果")
            st.image(res_img, use_container_width=True)

        # ================= 性能报告 =================
        st.divider()
        st.subheader("📊 智能分析报告")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("推理耗时", f"{inference_time:.2f} ms")
        m2.metric("目标总数", f"{len(boxes)} 个")
        m3.metric("当前模型", model_version)

        if class_counts:
            chart_data = pd.DataFrame(
                list(class_counts.items()),
                columns=["类别", "数量"]
            ).set_index("类别")
            st.bar_chart(chart_data)
            
            with st.expander("查看详细数据"):
                for i, box in enumerate(boxes):
                    cls_name = names[int(box.cls)]
                    conf = float(box.conf)
                    st.text(f"#{i+1}: {cls_name} (Conf: {conf:.2f})")
        else:
            st.info("未检测到目标")
