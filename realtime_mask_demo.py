import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "mask_detector.h5"
IMG_SIZE = 128
labels = ["No Mask", "Mask"]

# load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Haarcascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
        face_norm = face_resized.astype("float32") / 255.0
        inp = np.expand_dims(face_norm, axis=0)  # shape (1,128,128,3)

        pred = model.predict(inp, verbose=0)[0][0]
        label = labels[1] if pred > 0.5 else labels[0]
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{label} ({pred:.2f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Mask Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
