import cv2
import numpy as np

face_proto = "deploy.prototxt"
face_model = "res10_300x300_ssd_iter_140000.caffemodel"
age_proto = "age_deploy.prototxt"
age_model = "age_net.caffemodel"

AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"]

print("[INFO] Loading models...")
face_net = cv2.dnn.readNet(face_proto, face_model)
age_net = cv2.dnn.readNet(age_proto, age_model)

print("[INFO] Starting video stream...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))

    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            face = frame[startY:endY, startX:endX]

            if face.shape[0] < 20 or face.shape[1] < 20:
                continue

            face_blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), (78.42633776, 87.76891437, 114.89584775), swapRB=False)

            age_net.setInput(face_blob)
            preds = age_net.forward()
            
            i = preds[0].argmax()
            age = AGE_BUCKETS[i]
            age_confidence = preds[0][i]

            text = f"Age: {age}"

            y = startY - 10 if startY - 10 > 10 else startY + 10
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, text, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Person and Age Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

print("[INFO] Cleaning up...")
cap.release()
cv2.destroyAllWindows()