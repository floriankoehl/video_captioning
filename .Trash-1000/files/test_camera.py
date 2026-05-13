import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

print("Camera opened successfully")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    print("Frame shape:", frame.shape)