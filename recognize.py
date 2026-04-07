import cv2
import numpy as np
import os
from datetime import datetime

# 🔥 Load trained model
model = cv2.face.LBPHFaceRecognizer_create()
model.read("face_model.yml")

# 🔥 Load labels
label_map = np.load("labels.npy", allow_pickle=True).item()

# 🔥 Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# 🔥 Roll number mapping (edit as needed)
roll_map = {
    "yana": "101",
    "riddhi": "102",
    "anushka": "103"
}
marked_today=set()

# 🔥 Attendance function
def mark_attendance(name):
    file = "attendance.csv"

    roll = roll_map.get(name, "000")
    date = datetime.now().strftime("%Y-%m-%d")
    time = datetime.now().strftime("%H:%M:%S")

    # Create file if not exists
    if not os.path.exists(file):
        with open(file, "w") as f:
            f.write("Name,Roll,Date,Time\n")

    with open(file, "r+") as f:
        data = f.readlines()

        entries = [line.strip().split(",") for line in data[1:]]

        # Avoid duplicate entry same day
        if not any(e[0] == name and e[2] == date for e in entries):
            f.write(f"{name},{roll},{date},{time}\n")

# 🔥 Camera start
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera not working ❌")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # ⚠ No face warning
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

            display_text = f"{name} ({roll_map.get(name)}) ✔"

        else:
            name = "Unknown"
            color = (0,0,255)
            display_text = "Unknown ❌"

        # 🔥 Draw box
        cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)

        # 🔥 Show text
        cv2.putText(frame, display_text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("AI Attendance System", frame)

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()