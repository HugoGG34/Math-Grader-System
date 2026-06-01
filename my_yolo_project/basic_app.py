import streamlit as st
from ultralytics import YOLO
from PIL import Image

# 1. 标题
st.title("YOLO11 Object Detection - Basic")

# 2. 加载模型
# 替换成你训练好的 best.pt 路径
model_path = '/workspace/my_yolo_project/runs/detect/train2/weights/best.pt' 
try:
    model = YOLO(model_path)
    st.success(f"模型加载成功: {model_path}")
except Exception as e:
    st.error(f"模型加载失败: {e}")

# 3. 文件上传
uploaded_file = st.file_uploader("上传一张图片", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # 4. 显示原图
    image = Image.open(uploaded_file)
    st.image(image, caption='原始图片', use_container_width=True)

    # 5. 点击按钮开始检测
    if st.button('开始检测'):
        with st.spinner('正在检测中...'):
            # 推理
            results = model.predict(image)
            
            # 获取画好框的图 (numpy array, BGR格式)
            res_plotted = results[0].plot() 
            
            # 6. 显示结果
            # 因为 OpenCV 是 BGR，Streamlit 需要 RGB，所以要转换一下颜色
            st.image(res_plotted[:, :, ::-1], caption='检测结果', use_container_width=True)