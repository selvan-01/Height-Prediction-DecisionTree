# ============================================
# 🚀 Height Prediction Web App (Decision Tree)
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# ----------- Page Config -----------
st.set_page_config(page_title="Height Predictor", page_icon="📏", layout="centered")

# ----------- Custom UI Styling (Gradient + Card Design) -----------
st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }
    .main {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
    }
    .stButton>button {
        background-color: #ff7eb3;
        color: white;
        border-radius: 10px;
        height: 3em;
        width: 100%;
        font-size: 18px;
    }
    .stNumberInput input {
        border-radius: 10px;
    }
    .css-1d391kg {
        background-color: transparent;
    }
    </style>
""", unsafe_allow_html=True)

# ----------- Title -----------
st.markdown("<h1 style='text-align:center;'>📏 Height Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Predict height based on age using Decision Tree 🌳</p>", unsafe_allow_html=True)

# ----------- Upload Dataset -----------
st.subheader("📂 Upload Dataset")
file = st.file_uploader("Upload CSV file", type=["csv"])

if file is not None:
    dataset = pd.read_csv(file)

    st.write("### 👀 Dataset Preview")
    st.dataframe(dataset.head())

    # ----------- Data Preparation -----------
    X = dataset.iloc[:, :-1].values
    Y = dataset.iloc[:, -1].values

    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.20, random_state=0
    )

    # ----------- Train Model -----------
    model = DecisionTreeRegressor()
    model.fit(x_train, y_train)

    # ----------- User Input -----------
    st.subheader("🎛️ Enter Age for Prediction")
    age = st.number_input("Enter Age", min_value=1, max_value=100, value=10)

    # ----------- Prediction Button -----------
    if st.button("🔮 Predict Height"):
        prediction = model.predict([[age]])
        st.success(f"📏 Predicted Height: {prediction[0]:.2f}")

    # ----------- Visualization -----------
    st.subheader("📊 Model Visualization")

    X_val = np.arange(min(x_train), max(x_train), 0.01)
    X_val = X_val.reshape((len(X_val), 1))

    fig, ax = plt.subplots()
    ax.scatter(x_train, y_train)
    ax.plot(X_val, model.predict(X_val))
    ax.set_title("Height Prediction (Decision Tree)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Height")

    st.pyplot(fig)

    # ----------- Evaluation -----------
    ypred = model.predict(x_test)

    mse = mean_squared_error(y_test, ypred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, ypred)

    st.subheader("📈 Model Performance")
    st.write(f"✅ RMSE: {rmse:.2f}")
    st.write(f"✅ R2 Score: {r2 * 100:.2f}%")

else:
    st.info("📌 Please upload a dataset to continue.")