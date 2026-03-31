# ⌚ Wearable Anomaly Detection: Circadian Rhythm Analytics
### Lightweight Deep Learning for Edge Health Monitoring

This project implements a sustainable, energy-efficient solution for monitoring circadian rhythm disruptions using Apple Watch data. Aligning with **SDG 3 (Good Health and Well-being)** and **SDG 9 (Industry, Innovation, and Infrastructure)**, it uses a lightweight Autoencoder to detect health anomalies with minimal computational overhead.

## 🚀 Overview
Circadian rhythms are 24-hour cycles that are part of the body’s internal clock, running in the background to carry out essential functions and processes. Disruptions can indicate early health issues. This system handles:
1. **Systematic Preprocessing**: Groups noisy, high-frequency wearable data into hourly windows.
2. **Feature Engineering**: Focuses on Heart Rate, Step Count, and Active Energy Burned.
3. **Deep Learning**: A compact LSTM-based Autoencoder trains on normal behavioral patterns.
4. **Anomalous Detection**: Flags deviations using mathematical reconstruction error thresholds.

---

## 🛠️ Tech Stack
- **Dashboard**: Streamlit
- **Deep Learning**: TensorFlow / Keras (LSTM Architecture)
- **Data Engineering**: Pandas, Scikit-Learn
- **Visualization**: Matplotlib, Seaborn(optional)

---

## 📁 Project Structure
- `preprocessing.py`: Cleans and normalizes raw Excel data into a continuous time-series.
- `train_model.py`: Designs and trains the "Brain" of the project (The Autoencoder).
- `app.py`: The live interactive dashboard showing biometric trends and flagged anomalies.
- `processed_circadian_data.csv`: The scaled, clean training data.
- `lightweight_circadian_autoencoder.keras`: The saved neural network weights.

---

## 🏗️ How to Run
1. **Go to the project folder:**
   ```bash
   cd "C:\Users\MUKKARA DIVYA SREE\.gemini\antigravity\scratch\wearable_anomaly_detection"
   ```
2. **Launch the Dashboard:**
   ```bash
   streamlit run app.py
   ```

## 📊 Methodology (The Science)
The Autoencoder learns to "compress" 24 hours of Your normal activity into a small bottleneck of 16 features. It then tries to "reconstruct" the original data.
- **Normal Day**: The reconstruction error is **LOW**.
- **Anomalous Day**: The reconstruction error is **HIGH**. This is flagged immediately as a circadian disruption.

---
**Developed as a B.Tech Project focusing on Lightweight Deep Learning and Digital Health Analytics.**
