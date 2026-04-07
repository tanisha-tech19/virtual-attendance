import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import numpy as np
from datetime import datetime
import os

st.set_page_config(page_title="AI Attendance", layout="wide")

# 💜 Neon Purple UI
st.markdown("""
<style>
body {
    background-color: #0f0c29;
    color: white;
}
h1 {
    text-align: center;
    color: #a855f7;
}
.card {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(145deg, #1e1b4b, #020617);
    box-shadow: 0 0 20px #a855f7;
    text-align: center;
    margin-bottom: 20px;
}
.metric {
    font-size: 28px;
    color: #a855f7;
}
</style>
""", unsafe_allow_html=True)

st.title("⚡ AI Smart Attendance Dashboard")

# 📂 Load Data
try:
    df = pd.read_csv("attendance.csv")
except:
    df = pd.DataFrame(columns=["Name","Roll","Date","Time"])

# 📊 Metrics
col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    <div class="card">
        <h3>Total Entries</h3>
        <div class="metric">{len(df)}</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    unique = df["Name"].nunique() if not df.empty else 0
    st.markdown(f"""
    <div class="card">
        <h3>Unique Students</h3>
        <div class="metric">{unique}</div>
    </div>
    """, unsafe_allow_html=True)

# 📋 Table
st.subheader("📋 Attendance Records")
st.dataframe(df, use_container_width=True)

# 📈 Daily Graph
st.subheader("📊 Daily Attendance")

if not df.empty and "Date" in df.columns:
    daily = df.groupby("Date")["Name"].count()

    fig, ax = plt.subplots()
    daily.plot(kind="bar", ax=ax)
    ax.set_ylabel("No. of Students")
    ax.set_title("Daily Attendance Count")
    st.pyplot(fig)
else:
    st.warning("No data available")

# 🎥 CAMERA SECTION
st.subheader("🎥 Live Smart Attendance")

start = st.button("Start Attendance")

FRAME_WINDOW = st.image([])

if start:

    model = cv2.face.LBPHFaceRecognizer_create()
    model.read("face_model.yml")

    label_map = np.load("labels.npy", allow_pickle=True).item()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    roll_map = {
        "yana": "101",
        "riddhi": "102",
        "anushka": "103"
    }

    marked_today = set()

    def mark_attendance(name):
        file = "attendance.csv"
        roll = roll_map.get(name, "000")
        date = datetime.now().strftime("%Y-%m-%d")
        time = datetime.now().strftime("%H:%M:%S")

        if not os.path.exists(file):
            with open(file, "w") as f:
                f.write("Name,Roll,Date,Time\n")

        with open(file, "r+") as f:
            data = f.readlines()
            entries = [line.strip().split(",") for line in data[1:]]

            if not any(e[0] == name and e[2] == date for e in entries):
                f.write(f"{name},{roll},{date},{time}\n")

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()

        if not ret:
            st.error("Camera not working")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            cv2.putText(frame, "Come properly in frame",
                        (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            label, confidence = model.predict(face)

            if confidence < 80:
                name = label_map[label]
                color = (0,255,0)

                if name not in marked_today:
                    mark_attendance(name)
                    marked_today.add(name)

                text = f"{name} ({roll_map.get(name)}) ✔"

            else:
                text = "Unknown ❌"
                color = (0,0,255)

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        FRAME_WINDOW.image(frame)

    cap.release()