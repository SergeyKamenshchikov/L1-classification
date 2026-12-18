from pathlib import Path

import pandas as pd
import streamlit as st

from predictor import Predictor


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.joblib"
EXCEL_PATH = APP_DIR / "reference.xlsx"
SHEET_NAME = 0  # Или точное имя вкладки, например "Справочник"


@st.cache_resource
def load_predictor(model_path):
    return Predictor(model_path)


@st.cache_data
def load_lookup(path, sheet_name, file_version):
    # file_version меняет ключ кеша при замене Excel-файла.
    df = pd.read_excel(
        path,
        sheet_name=sheet_name,
        engine="openpyxl",
        dtype=str,
        keep_default_na=False,
    )
    df.columns = df.columns.str.strip()

    service_col = "Услуга" if "Услуга" in df.columns else "Услага"
    columns = ["Тип обращения.ID", service_col, "Тип обращения"]

    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"В Excel нет столбцов: {', '.join(missing)}")

    lookup = {}
    for row_num, row in enumerate(
        df[columns].itertuples(index=False, name=None), start=2
    ):
        class_id, service, request_type = (value.strip() for value in row)
        if not class_id:
            continue

        pair = (service, request_type)
        if class_id in lookup and lookup[class_id] != pair:
            raise ValueError(
                f"Для ID {class_id} найдены разные значения. "
                f"Проверьте строку {row_num} в Excel."
            )
        lookup[class_id] = pair

    return lookup


st.set_page_config(page_title="Классификатор обращений")
st.title("Классификатор обращений")

with st.form("classifier"):
    text = st.text_area(
        "Текст обращения",
        placeholder="Например: ошибка на киоске",
        height=130,
    )
    submitted = st.form_submit_button("Определить класс", type="primary")

if submitted:
    text = text.strip()

    if not text:
        st.warning("Введите текст обращения.")
        st.stop()

    for path in (MODEL_PATH, EXCEL_PATH):
        if not path.is_file():
            st.error(f"Файл {path.name} не найден рядом с app.py.")
            st.stop()

    try:
        lookup = load_lookup(
            EXCEL_PATH, SHEET_NAME, EXCEL_PATH.stat().st_mtime_ns
        )
    except ValueError as exc:
        st.error(f"Не удалось загрузить справочник: {exc}")
        st.stop()

    predictor = load_predictor(MODEL_PATH)
    class_id = str(predictor.predict(text)).strip()
    match = lookup.get(class_id)

    if match is None:
        st.warning("Этот ID не найден в справочнике.")
    else:
        service, request_type = match
        st.text(f"Услуга: {service or 'не заполнено'}")
        st.text(f"Тип обращения: {request_type or 'не заполнено'}")

    st.text(f"ID типа обращения: {class_id}")
