import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import json
from datetime import datetime
import pandas as pd
import os

# ==========================================
# 1. НАСТРОЙКИ СТРАНИЦЫ И ФАЙЛОВ
# ==========================================
st.set_page_config(page_title="Анализ Парковки", page_icon="🚗", layout="centered")

st.title("🚗 Детектор занятости парковочного места")
st.markdown("Загрузи фотографию парковочного места, и нейросеть (EfficientNet-B0) определит, свободно оно или занято.")

HISTORY_FILE = "history.json"

# ==========================================
# 2. ЗАГРУЗКА МОДЕЛИ
# ==========================================
@st.cache_resource
def load_model():
    model = models.efficientnet_b0(weights=None) 
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    weights_path = "efficientnet_b0.pth" 
    
    try:
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
    except FileNotFoundError:
        st.error(f"❌ Файл модели '{weights_path}' не найден! Положи его рядом с app.py.")
        return None
        
    model.eval() 
    return model

model = load_model()

# ==========================================
# 3. ПОДГОТОВКА ИЗОБРАЖЕНИЯ (Трансформации)
# ==========================================
preprocess = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Функция сохранения истории
def save_to_history(filename, status, conf_empty, conf_occupied):
    record = {
        "Дата": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Файл": filename,
        "Статус": status,
        "Увер. Свободно (%)": round(conf_empty, 2),
        "Увер. Занято (%)": round(conf_occupied, 2)
    }
    
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                history = json.load(f)
        except json.JSONDecodeError:
            pass
            
    history.append(record)
    
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4, ensure_ascii=False)

# ==========================================
# 4. ИНТЕРФЕЙС И ЛОГИКА АНАЛИЗА
# ==========================================
uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Загруженное изображение", use_column_width=True)
    
    if st.button("Проанализировать место"):
        with st.spinner("Нейросеть думает..."):
            input_tensor = preprocess(image)
            input_batch = input_tensor.unsqueeze(0) 
            
            with torch.no_grad():
                output = model(input_batch)
                
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            conf_empty = probabilities[0].item() * 100
            conf_occupied = probabilities[1].item() * 100
            
            if conf_occupied > conf_empty:
                status_text = "Занято"
                st.error(f"🔴 Место ЗАНЯТО (Уверенность: {conf_occupied:.1f}%)")
            else:
                status_text = "Свободно"
                st.success(f"🟢 Место СВОБОДНО (Уверенность: {conf_empty:.1f}%)")
                
            with st.expander("Технические детали"):
                st.write(f"Вероятность 'Свободно': {conf_empty:.2f}%")
                st.write(f"Вероятность 'Занято': {conf_occupied:.2f}%")
            
            # Сохраняем результат в историю
            save_to_history(uploaded_file.name, status_text, conf_empty, conf_occupied)

# ==========================================
# 5. ВЫВОД СТАТИСТИКИ И ИСТОРИИ
# ==========================================
st.markdown("---")
st.subheader("📊 История проверок")

if os.path.exists(HISTORY_FILE):
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            history_data = json.load(f)
        
        if history_data:
            df = pd.DataFrame(history_data)
            st.dataframe(df, use_container_width=True)
            
            # Генерация CSV для скачивания
            csv = df.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                label="📥 Скачать отчет (Excel/CSV)",
                data=csv,
                file_name='parking_stats.csv',
                mime='text/csv',
            )
    except Exception as e:
        st.warning("Не удалось загрузить историю.")
else:
    st.info("История проверок пока пуста. Загрузите и проанализируйте первое изображение.")