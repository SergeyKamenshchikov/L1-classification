from pathlib import Path

import streamlit as st

from predictor import OTHERS, Predictor

MODEL_PATH = Path(__file__).resolve().with_name("model.joblib")

st.set_page_config(page_title="Классификатор обращений")
st.title("Классификатор обращений ресторанов")


@st.cache_resource
def load_predictor():
    return Predictor(MODEL_PATH)


with st.form("classify_request"):
    text = st.text_area(
        "Текст обращения",
        placeholder="Например: Не печатается чек на кассе",
        height=160,
    )
    submitted = st.form_submit_button("Определить класс")

if submitted:
    if not text.strip():
        st.warning("Введите текст обращения.")
    elif not MODEL_PATH.is_file():
        st.error("Файл model.joblib не найден рядом с app.py.")
    else:
        with st.spinner("Определяем класс…"):
            predicted_class = load_predictor().predict(text)

        st.subheader("Класс обращения")
        st.text(predicted_class)

        if predicted_class == OTHERS:
            st.caption("Модель не выбрала ни один из целевых типов.")
