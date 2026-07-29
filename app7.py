import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Sayfa Yapılandırması
st.set_page_config(page_title="Pirinç Sınıflandırma", page_icon="🌾")

@st.cache_resource
def load_model():
    # Model dosyasını yükle
    model = tf.keras.models.load_model('rice_image.keras')
    # Paylaştığın görseldeki etiket sözlüğü
    labels = {
        0: "Karacadag",
        1: "Basmati",
        2: "Jasmine",
        3: "Arborio",
        4: "Ipsala"
    }
    return model, labels

model, labels = load_model()

st.title("🌾 Pirinç Türü Tespit Sistemi")

img_file = st.camera_input("Pirinç fotoğrafı çekin")
uploaded_file = st.file_uploader("Veya dosya yükleyin", type=["jpg", "png", "jpeg"])

target_file = img_file if img_file is not None else uploaded_file

if target_file:
    image = Image.open(target_file).convert('RGB')
    st.image(image, caption='İşlenen Resim', use_container_width=True)
    
    # EĞİTİM PARAMETRELERİNE UYGUN ÖN İŞLEME
    # 1. Boyutlandırma: 64x64
    img = image.resize((64, 64)) 
    # 2. Normalizasyon: 1/255.0
    img_array = np.array(img).astype('float32') / 255.0
    # 3. Boyut genişletme (Batch size)
    img_array = np.expand_dims(img_array, axis=0)

    # Tahmin
    with st.spinner('Analiz ediliyor...'):
        prediction = model.predict(img_array)
        class_id = np.argmax(prediction)
        confidence = np.max(prediction) * 100

    # Sonuç Gösterimi
    st.success(f"### Tahmin: {labels[class_id]}")
    st.write(f"**Güven Oranı:** %{confidence:.2f}")
    st.progress(min(int(confidence), 100))