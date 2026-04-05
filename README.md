# 🔧 AI Predictive Maintenance System (LSTM + Real-Time Dashboard)

## 🚀 Overview
This project is a real-time predictive maintenance system that predicts the **Remaining Useful Life (RUL)** of machines using **LSTM deep learning** on the NASA CMAPSS dataset.

It includes:
- 🔥 LSTM-based time-series prediction
- 📊 Real-time dashboard (Streamlit)
- 🚨 Anomaly detection (Isolation Forest)
- 📉 Live RUL trend visualization

---

## 🧠 Features

- ✅ Predict Remaining Useful Life (RUL)
- 📡 Real-time sensor data simulation
- 📊 Interactive graphs (RUL + Sensors)
- 🚨 Anomaly detection overlay
- 🎯 Sensor selection dropdown
- 🌙 Dark theme dashboard

---

## 🏗️ Project Structure
predictive-maintenance/
│
├── train_lstm.py
├── app_lstm.py
├── lstm_rul_model.keras
├── scaler.pkl
├── requirements.txt
└── README.md


---

## 📥 Dataset

NASA Turbofan Engine Dataset (CMAPSS)

Download from Kaggle:
https://www.kaggle.com/datasets/fareselgohary003/nasa-cmapss-turbofan-engine-rul-dataset

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/ai-predictive-maintenance-lstm-dashboard.git
cd ai-predictive-maintenance-lstm-dashboard

pip install -r requirements.txt

🧪 Train Model
python train.py

▶️ Run Dashboard
streamlit run app.py

📊 Tech Stack
Python
TensorFlow / Keras
Scikit-learn
Pandas, NumPy
Streamlit
Plotly

🏆 Results
- Accurate RUL prediction using LSTM
- Real-time monitoring dashboard
- Intelligent anomaly detection

📌 Future Improvements
- 📡 IoT sensor integration (MQTT/Kafka)
- ☁️ Cloud deployment (AWS / Render)
- 🔔 Email/SMS alert system
- 🔐 User authentication system


👨‍💻 Author

- Vighnesh M