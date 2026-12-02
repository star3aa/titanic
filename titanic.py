"""第二階段：使用隨機森林預測 Titanic 乘客的生存情形。"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier


DATA_FILE = Path(__file__).resolve().parent / "titanic_cleaned.csv"
FEATURE_COLUMNS = [
    "pclass", "sex", "age", "sibsp", "parch", "fare",
    "embarked_C", "embarked_Q", "embarked_S",
]


@st.cache_resource
def train_model() -> RandomForestClassifier:
    """讀取清理後的 CSV，訓練並快取隨機森林模型。"""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "找不到 titanic_cleaned.csv，請先執行：python prepare_data.py"
        )
    data = pd.read_csv(DATA_FILE)
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(data[FEATURE_COLUMNS], data["survived"])
    return model


st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢")
st.title("🚢 Titanic 乘客生存預測")
st.write("輸入乘客資料，使用隨機森林模型估計生存可能性。")

try:
    model = train_model()
except (FileNotFoundError, pd.errors.EmptyDataError) as error:
    st.error(str(error))
    st.stop()

with st.form("passenger_form"):
    st.subheader("乘客資料")
    left, right = st.columns(2)

    with left:
        pclass = st.selectbox("船艙等級", options=[1, 2, 3], index=2)
        sex_label = st.selectbox("性別", options=["男性", "女性"])
        age = st.number_input("年齡", min_value=0.0, max_value=100.0, value=30.0, step=1.0)
        fare = st.number_input("票價", min_value=0.0, max_value=600.0, value=32.0, step=1.0)

    with right:
        sibsp = st.number_input("同行兄弟姊妹／配偶數", min_value=0, max_value=10, value=0, step=1)
        parch = st.number_input("同行父母／子女數", min_value=0, max_value=10, value=0, step=1)
        embarked_label = st.selectbox(
            "登船港口",
            options=["Southampton (S)", "Cherbourg (C)", "Queenstown (Q)"],
        )
    submitted = st.form_submit_button("預測生存結果", type="primary")

if submitted:
    # 將表單選項轉成與訓練 CSV 一樣的數值欄位。
    embarked_code = embarked_label[-2]
    passenger = pd.DataFrame(
        [[
            pclass,
            1 if sex_label == "女性" else 0,
            age,
            sibsp,
            parch,
            fare,
            int(embarked_code == "C"),
            int(embarked_code == "Q"),
            int(embarked_code == "S"),
        ]],
        columns=FEATURE_COLUMNS,
    )
    prediction = int(model.predict(passenger)[0])
    survival_probability = float(model.predict_proba(passenger)[0][1])

    if prediction == 1:
        st.success(f"模型預測：較可能生存（生存機率 {survival_probability:.1%}）")
    else:
        st.warning(f"模型預測：較可能未生存（生存機率 {survival_probability:.1%}）")
