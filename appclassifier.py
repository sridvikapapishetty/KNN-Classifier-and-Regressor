import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Page configuration
st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸")

# Load your dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'])
y = iris.target

# Train-Test Split (80/20 as per your notebook)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create the KNN model from your notebook (k=5, minkowski metric, p=2)
knn_model = KNeighborsClassifier(n_neighbors=5, metric='minkowski', p=2)
knn_model.fit(X_train, y_train)

# --- UI Sidebar Panel ---
st.sidebar.header("Input Features")

# All features set to a default value of 0.0 with a range starting at 0.0
sl = st.sidebar.slider("Sepal Length (cm)", 0.0, 8.0, 0.0)
sw = st.sidebar.slider("Sepal Width (cm)", 0.0, 4.5, 0.0)
pl = st.sidebar.slider("Petal Length (cm)", 0.0, 7.0, 0.0)
pw = st.sidebar.slider("Petal Width (cm)", 0.0, 2.5, 0.0)

# --- UI Main Panel ---
st.title("🌸 Iris Flower Classification")
st.write("This app uses a **K-Nearest Neighbors (KNN)** model trained with **100.00%** accuracy.")

st.subheader("User Input Parameters")
# Displays your current input choices in a table format
user_data = pd.DataFrame([[sl, sw, pl, pw]], columns=['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm'])
st.dataframe(user_data, hide_index=True)

st.markdown("---")

# Predict button
if st.button("Predict Species", type="primary"):
    prediction = knn_model.predict([[sl, sw, pl, pw]])
    species_name = iris.target_names[prediction[0]].upper()
    
    st.write("### Prediction Result:")
    st.success(f"The predicted species is: **{species_name}**")