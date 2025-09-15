import streamlit as st
import numpy as np
import pickle
from sklearn.datasets import load_iris

iris = load_iris()

with open('iris_pipeline.pkl', 'rb') as f:
    pipeline = pickle.load(f)

st.set_page_config(
    page_title="Iris Flower Predictor ",
    layout="centered",
)

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    h1, h2, h3, h4 {
        color: #ffd700;
    }
    .stButton>button {
        background-color: #ff7f50;
        color: white;
        border-radius: 12px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    .stNumberInput>div>input {
        background-color: #1e1e1e;
        color: #ffffff;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Iris Flower Predictor")
st.write("Enter the measurements below to predict the Iris species.")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, max_value=10.0, value=5.0)
    sepal_width  = st.number_input("Sepal Width (cm)", min_value=0.0, max_value=10.0, value=3.5)
with col2:
    petal_length = st.number_input("Petal Length (cm)", min_value=0.0, max_value=10.0, value=1.5)
    petal_width  = st.number_input("Petal Width (cm)", min_value=0.0, max_value=10.0, value=0.2)

if st.button("Predict"):
    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    pred_class = pipeline.predict(data)[0]
    pred_prob  = pipeline.predict_proba(data).max()
    
    st.markdown(
        f"<h3 style='color:#00ff00'>Predicted Class: {iris.target_names[pred_class]}</h3>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<h4 style='color:#00ffff'>Prediction Probability: {pred_prob:.2f}</h4>",
        unsafe_allow_html=True
    )
