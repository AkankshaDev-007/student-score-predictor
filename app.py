import streamlit as st
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

# Page settings
st.set_page_config(
    page_title="Student Score Predictor",
    page_icon="🎓",
    layout="centered"
)


# Load model
model = joblib.load("models/student_score_model.pkl")
# Load dataset
data = pd.read_csv("data/student-score.csv")

# Features
X = data[["Hours_Studied", "Previous_Score", "Attendance"]]

# Target
y = data["Final_Score"]

# Predict on all data
predictions = model.predict(X)

# Calculate metrics
mae = mean_absolute_error(y, predictions)
r2 = r2_score(y, predictions)


# Title
st.title("🎓 Student Score Predictor")
st.write("Predict a student's final score using Machine Learning.")
st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("R² Score", f"{r2:.2f}")
st.divider()

# Inputs
hours = st.slider("📚 Hours Studied", 0, 12, 5)
previous = st.slider("📝 Previous Score", 0, 100, 60)
attendance = st.slider("🏫 Attendance (%)", 0, 100, 80)

if st.button("🚀 Predict Score"):
    prediction = model.predict([[hours, previous, attendance]])

    st.success(f"🎯 Predicted Final Score: **{prediction[0]:.2f}**")