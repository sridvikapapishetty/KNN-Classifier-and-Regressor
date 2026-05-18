import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Page configuration
st.set_page_config(page_title="Iris Target Regressor", page_icon="📈")

# Load your dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'])
y = iris.target

# Train-Test Split (80/20 as per your notebook)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the KNN Regression model from your notebook (k=5, minkowski metric, p=2)
knn_regressor = KNeighborsRegressor(n_neighbors=5, metric='minkowski', p=2)
knn_regressor.fit(X_train, y_train)

# Calculate model evaluation metrics for the dashboard display
y_pred_test = knn_regressor.predict(X_test)
mse = mean_squared_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)

# --- UI Sidebar Panel ---
st.sidebar.header("Input Features")

# All features set to a default value of 0.0 with a range starting at 0.0
sl = st.sidebar.slider("Sepal Length (cm)", 0.0, 8.0, 0.0)
sw = st.sidebar.slider("Sepal Width (cm)", 0.0, 4.5, 0.0)
pl = st.sidebar.slider("Petal Length (cm)", 0.0, 7.0, 0.0)
pw = st.sidebar.slider("Petal Width (cm)", 0.0, 2.5, 0.0)

# --- UI Main Panel ---
st.title("📈 Iris Target Value Regression")
st.write("This app uses a **K-Nearest Neighbors (KNN) Regressor** model to predict continuous numerical values.")

st.subheader("User Input Parameters")
# Displays your current input choices in a table format
user_data = pd.DataFrame([[sl, sw, pl, pw]], columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])
st.dataframe(user_data, hide_index=True)

# Performance metrics columns from your notebook execution
st.subheader("Model Performance Evaluation")
c1, c2 = st.columns(2)
c1.metric(label="Mean Squared Error (MSE)", value=f"{mse:.4f}")
c2.metric(label="R² Explanation Score", value=f"{r2:.4f}")

st.markdown("---")

# Predict button
if st.button("Predict Target Value", type="primary"):
    prediction = knn_regressor.predict([[sl, sw, pl, pw]])
    
    st.write("### Prediction Result:")
    st.info(f"The continuous calculated target projection value is: **{prediction[0]:.4f}**")