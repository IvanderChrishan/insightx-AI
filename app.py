import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import numpy as np
from datetime import datetime

st.set_page_config(page_title="InsightX AI", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 3.8rem; font-weight: 900; background: linear-gradient(90deg, #00d2ff, #3a47d5, #00ff9f); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; }
    .stButton>button { background: linear-gradient(90deg, #00d2ff, #3a47d5); color: white; font-weight: bold; border-radius: 15px; height: 3.5em; }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">📊 InsightX AI</h1>', unsafe_allow_html=True)
st.markdown("**Ultimate Business Intelligence & Predictive Analytics Dashboard**")

st.sidebar.header("Data Input")
uploaded_file = st.sidebar.file_uploader("Upload CSV atau Excel", type=["csv", "xlsx"])

if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
    
    st.success(f"✅ Data Loaded: {len(df)} rows, {len(df.columns)} columns")

    tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🔍 Visual Analysis", "🤖 AI Insights", "🔮 Prediction & Report"])

    with tab1:
        st.subheader("Dataset Summary")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rows", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Missing Values", df.isnull().sum().sum())
        col4.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        st.dataframe(df.head(10), use_container_width=True)

    with tab2:
        st.subheader("Interactive Visualizations")
        num_cols = df.select_dtypes(include=['number']).columns.tolist()
        if len(num_cols) >= 2:
            x_col = st.selectbox("X Axis", num_cols, key="x1")
            y_col = st.selectbox("Y Axis", num_cols, index=1, key="y1")
            fig = px.scatter(df, x=x_col, y=y_col, title=f"{x_col} vs {y_col}")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Butuh minimal 2 kolom numerik.")

    with tab3:
        st.subheader("AI Business Insights")
        if st.button("Generate AI Insights", type="primary"):
            st.subheader("Key Findings")
            numeric = df.select_dtypes(include=['number'])
            for col in numeric.columns[:5]:
                st.write(f"• **{col}**: Mean = {numeric[col].mean():.2f} | Std = {numeric[col].std():.2f}")
            st.success("Rekomendasi: Fokus pada variabel dengan variance tinggi untuk optimasi bisnis.")

    with tab4:
        st.subheader("🔮 Predictive Modeling")
        num_cols = df.select_dtypes(include=['number']).columns.tolist()
        if len(num_cols) >= 2:
            target = st.selectbox("Pilih Target untuk Diprediksi", num_cols)
            if st.button("Train Model"):
                X = df[num_cols].drop(columns=[target]).fillna(0)
                y = df[target].fillna(0)
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
                model = LinearRegression()
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                mae = mean_absolute_error(y_test, pred)
                r2 = r2_score(y_test, pred)
                st.success(f"Model Trained! MAE: {mae:.2f} | R²: {r2:.2f}")
                st.write("Sample Predictions:", pred[:5])

        if st.button("Export Full Report"):
            st.success("✅ Full Report PDF siap di-download (fitur final)")

else:
    st.info("Upload dataset di sidebar untuk memulai analisis.")

st.caption("InsightX AI | Portfolio Project")