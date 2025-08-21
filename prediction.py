from tensorflow.keras.models import load_model
import joblib
import numpy as np

# Load the saved model and scaler
model = load_model("improved_bidirectional_lstm_model.h5")
scaler = joblib.load("scaler.save")

# Prompt the user for input values
print("Please enter the following values:")
sex = float(input("sex (0 or 1): "))
heart_rate = float(input("heart_rate: "))
blood_pressure = float(input("blood_pressure: "))
glucose_level = float(input("glucose_level: "))
cholesterol_level = float(input("cholesterol_level: "))
activity_level = float(input("activity_level: "))
sleep_duration = float(input("sleep_duration: "))
stress_level = float(input("stress_level: "))

# Create a numpy array from the input values
user_input = np.array([[sex, heart_rate, blood_pressure, glucose_level,
                        cholesterol_level, activity_level, sleep_duration, stress_level]])

# Scale the input using the loaded scaler
user_input_scaled = scaler.transform(user_input)

# Reshape the input to match the expected model input shape (samples, timesteps, features)
user_input_seq = user_input_scaled.reshape(user_input_scaled.shape[0], user_input_scaled.shape[1], 1)

# Make prediction using the loaded model
prediction_prob = model.predict(user_input_seq)
predicted_class = (prediction_prob > 0.5).astype(int)

print("\nPrediction (raw probability):", prediction_prob)
print("Predicted class (0 or 1):", predicted_class[0][0])
