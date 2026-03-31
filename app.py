import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model # type: ignore
import plotly.graph_objects as go
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Circadian AI Analyst", page_icon="📈", layout="wide")

st.title("⌚ Wearable Anomaly Detection: Interactive Dashboard")
st.markdown("""
Welcome to your **Self-Analyzing Circadian Watch**. This dashboard detects anomalies using an **LSTM Autoencoder** 
and identifies which specific biometric caused the disruption (The "Primary Disruptor").
""")

# --- CACHED FUNCTIONS ---
@st.cache_data
def load_data():
    if not os.path.exists("processed_circadian_data.csv"):
        return None
    return pd.read_csv("processed_circadian_data.csv", index_col='Hour', parse_dates=True)

@st.cache_resource
def load_nn_model():
    if not os.path.exists("lightweight_circadian_autoencoder.keras"):
        return None
    return load_model("lightweight_circadian_autoencoder.keras")

def create_sequences(data, time_steps=24):
    Xs = []
    for i in range(len(data) - time_steps):
        Xs.append(data.iloc[i:(i+time_steps)].values)
    return np.array(Xs)

# --- LOAD DATA & MODEL ---
df = load_data()
model = load_nn_model()

if df is None:
    st.error("Missing Preprocessed Data! Run `preprocessing.py` first.")
elif model is None:
    st.error("Missing Trained AI Model! Run `train_model.py` first.")
else:
    # --- CONTROLS ---
    st.sidebar.header("🛠️ AI Controls")
    TIME_STEPS = st.sidebar.slider("Circadian Window (Hours)", 12, 48, 24)
    sensitivity = st.sidebar.slider("Anomaly Sensitivity", 1.0, 5.0, 3.0, 0.1)

    # --- INFERENCE ---
    with st.spinner("AI is analyzing your circadian history..."):
        X_test = create_sequences(df, TIME_STEPS)
        X_pred = model.predict(X_test)
        
        # 1. Overall Error
        mae_loss = np.mean(np.abs(X_pred - X_test), axis=(1, 2))
        
        # 2. Attribute-wise Error (to find the loser)
        sample_feature_err = np.mean(np.abs(X_pred - X_test), axis=1) # (N, 3)
        
        # Threshold logic
        threshold = np.mean(mae_loss) + (sensitivity * np.std(mae_loss))
        
        error_df = pd.DataFrame({'MAE': mae_loss}, index=df.index[TIME_STEPS:])
        error_df['Anomaly'] = error_df.MAE > threshold
        
        total_anomalies = error_df['Anomaly'].sum()
        feature_names = ['Active_Energy', 'Heart_Rate', 'Step_Count']
        recent_err = sample_feature_err[-1] if len(sample_feature_err) > 0 else [0,0,0]
    
    # --- 1. METRICS & HUMOROUS DIAGNOSTICS (PRIORITIZED) ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Status", "DETECTING" if total_anomalies > 0 else "STABLE")
    c2.metric("Detected Disruptions", f"{int(total_anomalies)} hrs")
    c3.metric("Loss Sensitivity", f"{sensitivity} σ")

    st.divider()
    st.subheader("🤖 Your AI Life Coach's Diagnostic Report")
    
    if total_anomalies == 0:
        st.success("✨ WOW: Your rhythm is so perfect it's actually boring. You're like a Swiss watch, but flesh and bone.")
    else:
        st.warning(f"🚨 DRAMA DETECTED: We found disruptions in your circadian rhythm.")
        
        # Identify most recent feature culprit
        culprit = feature_names[np.argmax(recent_err)]
        st.info(f"**Current Pressure Point:** `{culprit}`")
        
        # Recommendations
        st.markdown(f"#### 🛋️ My Advice for `{culprit.replace('_', ' ')}`")
        if culprit == 'Heart_Rate':
            st.write("🕵️ **Analysis**: Your heart is beating like it just saw a ghost (or you're on your 10th coffee).")
            st.write("💡 **Fix**: Put down the energy drink, stop stalking your ex on Instagram, and try some deep breaths. Sleep might help too—try it some time!")
        elif culprit == 'Step_Count':
            st.write("🕵️ **Analysis**: You're currently as active as a decorative bowl of fruit. My records show zero movement.")
            st.write("💡 **Fix**: Stand up before you become part of the furniture. A 10-minute walk won't kill you, but staying horizontal might!")
        elif culprit == 'Active_Energy':
            st.write("🕵️ **Analysis**: Your metabolic output is at 'power saver' mode. You're barely burning enough fuel to run a calculator.")
            st.write("💡 **Fix**: Move your molecules! Chase a squirrel, do some jumping jacks, or just walk to the kitchen. Your body is an engine, not a paperweight.")

    # --- 2. UNIFIED MULTI-METRIC ANALYTICS (INTERACTIVE ZOOMING) ---
    st.divider()
    st.subheader("📊 Unified Circadian Dashboard")
    st.info("💡 **Pro-Tip:** Hover anywhere on the line to see all biometrics simultaneously. Use the zoom box to inspect a specific day in high-resolution detail.")

    # Building the Unified Global Health Figure
    fig = go.Figure()
    
    colors = {'Heart_Rate': '#FF2D55', 'Step_Count': '#5856D6', 'Active_Energy': '#FFCC00'}
    aliases = {'Heart_Rate': 'Heart Rate (bpm/norm)', 'Step_Count': 'Activity (steps/norm)', 'Active_Energy': 'Metabolic (kcal/norm)'}

    for feat in feature_names:
        # Plot the Base Rhythm Trace
        fig.add_trace(go.Scatter(
            x=df.index[TIME_STEPS:], 
            y=df[feat].iloc[TIME_STEPS:],
            mode='lines',
            name=aliases[feat],
            line=dict(color=colors[feat], width=1.5),
            opacity=0.6,
            hovertemplate=f"<b>{feat.replace('_', ' ')}:</b> %{{y:.3f}}<extra></extra>"
        ))
        
        # Overlay the Anomaly Highlight Traces (Specific to each feature)
        # We only show anomalies for the feature if it's the "Primary Disruptor" for that hour
        # (Though current logic shows global anomaly, we'll keep it crisp)
        anomalies = error_df[error_df['Anomaly'] == True]
        
        fig.add_trace(go.Scatter(
            x=anomalies.index, 
            y=df.loc[anomalies.index, feat],
            mode='markers',
            name=f'(Anomaly-{feat})',
            marker=dict(color='#FF3B30', size=8, symbol='circle'),
            # Custom Hover Label: (anomaly-attribute) + Value
            hovertemplate=f"⚡ <b>(Anomaly-{feat})</b><br>Value: %{{y:.3f}}<extra></extra>",
            showlegend=False
        ))

    fig.update_layout(
        title="<b>Comprehensive Biometric Rhythm & AI Anomaly Detection</b>",
        xaxis_title="Timeline (Hourly Windows)",
        yaxis_title="Normalized Biological Intensity (0.00 - 1.00)",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=650, # Bigger height for clarity
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#222", font_size=13, font_family="Outfit"),
        margin=dict(l=20, r=20, t=100, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("Analysis Crystal Clear! You can now correlate Heart Rate and Movement disruptions in one view.")

