import streamlit as st
import face_recognition
from PIL import Image, ImageDraw
import numpy as np

st.title("极简人脸检测工具")
st.subheader("上传图片检测人脸位置")

uploaded_file = st.file_uploader("上传图片", type=["jpg", "jpeg", "png"])
if uploaded_file is None:
    st.info("请上传一张图片进行检测")
    st.stop()

image = Image.open(uploaded_file)
image_np = np.array(image)
face_locations = face_recognition.face_locations(image_np)

image_draw = ImageDraw.Draw(image)
for (top, right, bottom, left) in face_locations:
    image_draw.rectangle([left, top, right, bottom], outline="red", width=3)

st.success(f"检测到 {len(face_locations)} 个人脸")
st.image(image, caption="检测结果（红色框为人脸）", use_column_width=True)
