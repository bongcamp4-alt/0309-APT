import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import unicodedata
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# 1. 페이지 설정 및 사이드바 폰트 크기 커스터마이징
st.set_page_config(page_title="🏠 서울 아파트 분석", layout="wide")
st.markdown("""
    <style>
    [data-testid="stSidebar"] { font-size: 20px; }
    [data-testid="stSidebar"] .st-emotion-cache-1647ite { font-size: 22px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# 2. 데이터 로드 및 전처리 (Cache Data)
@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)
    # 인코딩 정규화 (NFC 표준화로 KeyError 방지)
    df.columns = [unicodedata.normalize('NFC', col.strip()) for col in df.columns]
    
    # 컬럼명 변경 딕셔너리 적용
    rename_columns = {
        'aptNm': '아파트', 'dealAmount': '거래금액', 'excluUseAr': '전용면적',
        'buildYear': '건축년도', 'floor': '층', 'dealYear': '년',
        'dealMonth': '월', 'dealDay': '일', 'umdNm': '법정동', '자치구': '자치구'
    }
    df = df.rename(columns=rename_columns)
    
    # 거래금액 수치형 변환
    if '거래금액' in df.columns and df['거래금액'].dtype == 'object':
        df['거래금액'] = pd.to_numeric(df['거래금액'].str.replace(',', ''), errors='coerce')
    
    df['건물나이'] = 2026 - df['건축년도']
    return df.dropna(subset=['거래금액', '전용면적', '자치구'])

# 3. 모델 학습 함수 (Cache Resource)
@st.cache_resource
def train_model(df):
    le = LabelEncoder()
    df['자치구코드'] = le.fit_transform(df['자치구'])
    features = ['전용면적', '건축년도', '층', '월', '건물나이', '자치구코드']
    X, y = df[features], df['거래금액']
    model = GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42)
    model.fit(X, y)
    return model, le, features, r2_score(y, model.predict(X)), mean_absolute_error(y, model.predict(X))

# 데이터 및 모델 준비
data = load_data('seoul_apt_2024.csv')
if data is not None:
    gb_model, le_dist, final_features, r2_val, mae_val = train_model(data)
    
    menu = st.sidebar.radio("📋 메뉴 선택", ["📊 대시보드", "🔮 가격 예측"])
    
    if menu == "📊 대시보드":
        st.title("📊 서울 아파트 실거래 분석")
        c1, c2, c3 = st.columns(3)
        c1.metric("총 거래건수", f"{len(data):,}건")
        c2.metric("평균 가격", f"{data['거래금액'].mean():,.0f}만원")
        c3.metric("중앙 가격", f"{data['거래금액'].median():,.0f}만원")
        st.plotly_chart(px.scatter(data, x='전용면적', y='거래금액', color='자치구', title="면적 대비 거래금액 분포"), use_container_width=True)

    elif menu == "🔮 가격 예측":
        st.title("🔮 AI 실거래가 예측")
        st.info(f"모델 성능: $R^2$ = {r2_val:.3f} / MAE = {mae_val:,.0f}만원")
        with st.form("p_form"):
            col1, col2 = st.columns(2)
            with col1:
                in_dist = st.selectbox("자치구 선택", sorted(data['자치구'].unique()))
                in_area = st.number_input("전용면적(㎡)", value=84.0)
                in_floor = st.number_input("층", value=10)
            with col2:
                in_year = st.number_input("건축년도", value=2010)
                in_month = st.slider("계약 월", 1, 12, 3)
            if st.form_submit_button("🚀 예측 실행"):
                input_df = pd.DataFrame([[in_area, in_year, in_floor, in_month, 2026-in_year, le_dist.transform([in_dist])[0]]], columns=final_features)
                pred = gb_model.predict(input_df)[0]
                st.success(f"### 🎯 AI 예상가: {pred:,.0f}만원 ({pred/10000:.2f}억원)")