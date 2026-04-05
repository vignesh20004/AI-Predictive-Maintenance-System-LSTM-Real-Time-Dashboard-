import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib

# -------------------------------
# Load Dataset (FIXED)
# -------------------------------
cols = ['unit', 'time', 'op1', 'op2', 'op3'] + [f'sensor_{i}' for i in range(1, 22)]

train = pd.read_csv(r'D:\Projects\Predictive Maintenance ML Model for Manufacturing\data\train_FD001.txt', sep='\s+', header=None)

# ✅ FIX: remove extra columns
train = train.iloc[:, :26]
train.columns = cols

# -------------------------------
# Create RUL
# -------------------------------
rul = train.groupby('unit')['time'].max().reset_index()
rul.columns = ['unit', 'max_time']
train = train.merge(rul, on='unit')
train['RUL'] = train['max_time'] - train['time']

# -------------------------------
# Features
# -------------------------------
features = [col for col in train.columns if col not in ['unit', 'time', 'RUL']]

# -------------------------------
# Scaling
# -------------------------------
scaler = MinMaxScaler()
train[features] = scaler.fit_transform(train[features])

# -------------------------------
# Create Sequences
# -------------------------------
def create_sequences(data, seq_length=30):
    X, y = [], []
    for unit in data['unit'].unique():
        unit_data = data[data['unit'] == unit]
        unit_data = unit_data.reset_index(drop=True)

        for i in range(len(unit_data) - seq_length):
            X.append(unit_data[features].iloc[i:i+seq_length].values)
            y.append(unit_data['RUL'].iloc[i+seq_length])

    return np.array(X), np.array(y)

SEQ_LEN = 30
X, y = create_sequences(train, SEQ_LEN)

print("Shape:", X.shape)

# -------------------------------
# Build LSTM Model
# -------------------------------
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(SEQ_LEN, len(features))),
    LSTM(32),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mean_squared_error'   # ✅ FIX (no mse error)
)

# -------------------------------
# Train
# -------------------------------
model.fit(X, y, epochs=5, batch_size=64)

# -------------------------------
# Save Model
# -------------------------------
model.save("lstm_rul_model.keras")   # ✅ NEW FORMAT
joblib.dump(scaler, "scaler.pkl")

print("✅ LSTM Model Saved Successfully!")