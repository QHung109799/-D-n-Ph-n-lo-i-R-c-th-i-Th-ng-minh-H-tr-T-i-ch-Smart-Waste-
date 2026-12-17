import streamlit as st
from PIL import Image
import os
import numpy as np
import tensorflow as tf
from info import CLASS_NAMES, INFO

st.set_page_config(page_title="Smart Waste DT09", layout="centered")
st.title("♻️ Smart Waste – Phân loại rác thải thông minh")
st.caption("Nhóm DT09 – 3 thành viên | MobileNetV2 Demo")

MODEL_PATH = "best_model.keras"

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def preprocess_image(img: Image.Image):
    img = img.convert("RGB").resize((224, 224))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

def show_result(img):
    st.image(img, caption="Ảnh đầu vào", use_container_width=True)
    model = load_model()
    probs = model.predict(preprocess_image(img), verbose=0)[0]
    idx = int(probs.argmax())
    conf = float(probs[idx]) * 100
    label = CLASS_NAMES[idx]
    vn, color, tip = INFO[label]
    st.success(f"**{vn}** ({label}) – Độ tin cậy: {conf:.1f}%")
    st.info(f"🗑️ Màu thùng: **{color}**\n\n💡 **Mẹo xử lý:** {tip}")
    if conf < 60:
        st.warning("⚠️ Độ tin cậy thấp (<60%) – Hãy đưa rác lại gần camera hơn hoặc chụp ảnh rõ hơn.")

if not os.path.exists(MODEL_PATH):
    st.warning("⏳ Chưa có best_model.keras. Hãy copy file từ Drive vào cùng thư mục app.py.")
else:
    tab1, tab2 = st.tabs(["📁 Upload ảnh", "📷 Webcam"])
    with tab1:
        uploaded = st.file_uploader("Chọn ảnh rác thải", type=["jpg", "jpeg", "png"])
        if uploaded:
            show_result(Image.open(uploaded))
    with tab2:
        cam = st.camera_input("Chụp ảnh rác qua webcam")
        if cam:
            show_result(Image.open(cam))