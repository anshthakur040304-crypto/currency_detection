import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyttsx3
import time

# 1. Initialize Model 
model = load_model('currency_model.h5')

# Labels matching your alphabetical folder order
labels = ['100 Rupees', '200 Rupees', '2000 Rupees', '500 Rupees', '50 Rupees', '10 Rupees', '20 Rupees']

# Function to handle speech on demand
def speak_out(text):
    try:
        engine = pyttsx3.init('sapi5')
        engine.setProperty('rate', 150)
        engine.setProperty('volume', 1.0)
        engine.say(text)
        engine.runAndWait()
        engine.stop() 
    except Exception as e:
        print(f"Audio Error: {e}")

cap = cv2.VideoCapture(0)

print("--- BlindAssist System Active ---")
print("MANUAL MODE: Press 's' to hear the denomination.")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break

    h, w, _ = frame.shape
    # Scanning guide box
    cv2.rectangle(frame, (w//4, h//4), (3*w//4, 3*h//4), (255, 255, 255), 2)

    # Prepare image for AI
    img = cv2.resize(frame, (128, 128)) 
    img_array = np.expand_dims(img, axis=0) / 255.0
    
    # AI Prediction
    prediction = model.predict(img_array, verbose=0)
    confidence = np.max(prediction)
    result = labels[np.argmax(prediction)]

    # Visual UI
    color = (0, 255, 0) if confidence > 0.6 else (0, 0, 255)
    cv2.putText(frame, f"AI Thinks: {result}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Confidence: {int(confidence*100)}%", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, "PRESS 'S' TO SPEAK", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    key = cv2.waitKey(1) & 0xFF

    # --- MANUAL VOICE LOGIC ONLY ---
    if key == ord('s'):
        if confidence > 0.5:
            print(f"Manual Check: {result}")
            speak_out(f"This is {result}")
        else:
            print("Low confidence - asking user to adjust")
            speak_out("Note not clear, please adjust")

    cv2.imshow('BlindAssist - Manual Mode', frame)
    
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()