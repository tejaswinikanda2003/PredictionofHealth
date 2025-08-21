import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, SimpleRNN, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ---------------------------
# 1. Load Data & EDA
# ---------------------------
data_file = 'healthcare_dataset.csv'
df = pd.read_csv(data_file)

print("Dataset shape:", df.shape)
print("Dataset columns:", df.columns)
print("First 5 rows:")
print(df.head())

# Distribution of target (RiskLevel)
plt.figure(figsize=(8, 4))
risk_counts = df['RiskLevel'].value_counts()
plt.bar(risk_counts.index.astype(str), risk_counts.values, color='skyblue')
plt.title('Distribution of RiskLevel')
plt.xlabel('RiskLevel')
plt.ylabel('Count')
plt.show()

# Histograms for input features
features = ['sex', 'heart_rate', 'blood_pressure', 'glucose_level',
            'cholesterol_level', 'activity_level', 'sleep_duration', 'stress_level']
df[features].hist(figsize=(14, 8), bins=20, color='salmon', edgecolor='black')
plt.tight_layout()
plt.show()

# Correlation matrix heatmap
plt.figure(figsize=(10, 8))
corr = df[features + ['RiskLevel']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.show()

# ---------------------------
# 2. Data Preprocessing
# ---------------------------
X = df[features].values
y = df['RiskLevel'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Reshape for RNN/LSTM: each sample becomes a sequence of 8 timesteps, with 1 feature per timestep.
X_seq = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
print("Reshaped X shape:", X_seq.shape)

X_train, X_test, y_train, y_test = train_test_split(X_seq, y, test_size=0.2, random_state=42)
print("Training samples:", X_train.shape[0], "| Test samples:", X_test.shape[0])

# Callbacks for training
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
]

max_epochs = 50  # Allow more training time

# ---------------------------
# 3. Further Improved Bidirectional LSTM Model
# ---------------------------
print("\nBuilding and training the further improved Bidirectional LSTM model...")

lstm_model = Sequential([
    Bidirectional(LSTM(128, return_sequences=True), input_shape=(X_seq.shape[1], X_seq.shape[2])),
    Dropout(0.1),
    BatchNormalization(),
    Bidirectional(LSTM(64)),
    Dropout(0.1),
    BatchNormalization(),
    Dense(64, activation='relu'),
    Dropout(0.1),
    Dense(1, activation='sigmoid')  # Using sigmoid for binary classification
])
lstm_model.compile(loss='binary_crossentropy', optimizer=Adam(), metrics=['accuracy'])
lstm_model.summary()

history_lstm = lstm_model.fit(X_train, y_train, epochs=max_epochs, batch_size=32,
                              validation_split=0.2, callbacks=callbacks)

score_lstm = lstm_model.evaluate(X_test, y_test, verbose=0)
print("\nFurther Improved Bidirectional LSTM Model Test Accuracy: {:.2f}%".format(score_lstm[1] * 100))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history_lstm.history['accuracy'], label='Train Accuracy')
plt.plot(history_lstm.history['val_accuracy'], label='Validation Accuracy')
plt.title('Bidirectional LSTM Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history_lstm.history['loss'], label='Train Loss')
plt.plot(history_lstm.history['val_loss'], label='Validation Loss')
plt.title('Bidirectional LSTM Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------
# 4. Further Improved Bidirectional SimpleRNN Model
# ---------------------------
print("\nBuilding and training the further improved Bidirectional SimpleRNN model...")

rnn_model = Sequential([
    Bidirectional(SimpleRNN(128, return_sequences=True), input_shape=(X_seq.shape[1], X_seq.shape[2])),
    Dropout(0.1),
    BatchNormalization(),
    Bidirectional(SimpleRNN(64)),
    Dropout(0.1),
    BatchNormalization(),
    Dense(64, activation='relu'),
    Dropout(0.1),
    Dense(1, activation='sigmoid')
])
rnn_model.compile(loss='binary_crossentropy', optimizer=Adam(), metrics=['accuracy'])
rnn_model.summary()

history_rnn = rnn_model.fit(X_train, y_train, epochs=max_epochs, batch_size=32,
                            validation_split=0.2, callbacks=callbacks)

score_rnn = rnn_model.evaluate(X_test, y_test, verbose=0)
print("\nFurther Improved Bidirectional SimpleRNN Model Test Accuracy: {:.2f}%".format(score_rnn[1] * 100))

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history_rnn.history['accuracy'], label='Train Accuracy')
plt.plot(history_rnn.history['val_accuracy'], label='Validation Accuracy')
plt.title('Bidirectional SimpleRNN Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history_rnn.history['loss'], label='Train Loss')
plt.plot(history_rnn.history['val_loss'], label='Validation Loss')
plt.title('Bidirectional SimpleRNN Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.tight_layout()
plt.show()
import joblib

# Save the trained model to a file
lstm_model.save("improved_bidirectional_lstm_model.h5")

# Save the scaler so that you can use the same scaling on new inputs
joblib.dump(scaler, "scaler.save")