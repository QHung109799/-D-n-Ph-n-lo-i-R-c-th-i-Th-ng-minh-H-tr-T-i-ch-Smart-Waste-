import streamlit as st
from PIL import Image

st.set_page_config(page_title="Smart Waste DT09", layout="centered")
st.title("♻️ Smart Waste – Phân loại rác thải thông minh")
st.caption("Nhóm DT09 – 3 thành viên | Streamlit Demo")

tab1, tab2 = st.tabs(["📁 Upload ảnh", "📷 Webcam"])

with tab1:
    uploaded = st.file_uploader("Chọn ảnh rác thải", type=["jpg", "jpeg", "png"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Ảnh đã tải lên", use_container_width=True)
        st.info("🔧 Model sẽ được tích hợp sau khi SV2 bàn giao best_model.keras.")

with tab2:
    cam = st.camera_input("Chụp ảnh rác qua webcam")
    if cam:
        img = Image.open(cam)
        st.image(img, caption="Ảnh từ webcam", use_container_width=True)
        st.info("🔧 Model sẽ được tích hợp sau.")