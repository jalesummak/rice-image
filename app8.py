import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Sayfa Yapılandırması
st.set_page_config(page_title="Pirinç Sınıflandırma - Pro", page_icon="🌾")

@st.cache_resource
def load_model():
    # Yeni Transfer Learning model adın
    model_path = 'rice_image_transferlearning.keras'
    # compile=False: MobileNetV2 katman uyumsuzluklarını engeller
    model = tf.keras.models.load_model(model_path, compile=False)
    
    # Pirinç etiketlerin
    labels = {
        0: "Karacadag",
        1: "Basmati",
        2: "Jasmine",
        3: "Arborio",
        4: "Ipsala"
    }
    return model, labels

model, labels = load_model()

st.title("🌾 Pirinç Türü Analizi (Transfer Learning)")

img_file = st.camera_input("Pirinç fotoğrafı çekin")
uploaded_file = st.file_uploader("Veya fotoğraf yükleyin", type=["jpg", "png", "jpeg"])

target_file = img_file if img_file is not None else uploaded_file

if target_file:
    image = Image.open(target_file).convert('RGB')
    st.image(image, caption='Analiz Edilen Resim', use_container_width=True)
    
    # TRANSFER LEARNING EĞİTİM PARAMETRELERİ
    # 1. Boyutlandırma: MobileNetV2 için 224x224
    img = image.resize((224, 224)) 
    img_array = np.array(img).astype('float32')
    
    # 2. Normalizasyon: MobileNetV2 standardı (-1 ile 1 arası)
    img_array = (img_array / 127.5) - 1.0
    img_array = np.expand_dims(img_array, axis=0)

    # Tahmin
    with st.spinner('Yüksek hassasiyetle analiz ediliyor...'):
        prediction = model.predict(img_array)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction) * 100

    # Sonuç Gösterimi
    st.success(f"### Tahmin: {labels[class_id]}")
    st.write(f"**Doğruluk Payı:** %{confidence:.2f}")
    st.progress(min(int(confidence), 100))