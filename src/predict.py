import joblib

# Load trained model
model = joblib.load("models/student_score_model.pkl")

# New student data
new_student = [[8, 78, 90]]

# Predict
prediction = model.predict(new_student)

print(f"Predicted Final Score: {prediction[0]:.2f}")