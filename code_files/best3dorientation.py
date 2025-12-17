import cv2
import numpy as np
from ultralytics import YOLO
import torch

# Path to your YOLO model
MODEL_PATH = 'C:\\Users\\shafi\\OneDrive\\Documents\\EECE692\\assignments\\Project\\YOLOCOLAB\\best.pt'

# Initialize YOLO model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO(MODEL_PATH)
model.to(device)

# Initialize webcam
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initialize ORB (or SIFT/SURF if installed)
orb = cv2.ORB_create()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Perform YOLO inference
    results = model.predict(source=frame, conf=0.4, save=False, device=device)

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Bounding box
            x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy().flatten())
            conf = box.conf.cpu().item()
            cls_idx = int(box.cls.cpu().item())
            cls = model.names[cls_idx] if model.names else str(cls_idx)

            # Crop region of interest (ROI) for detected object
            roi = frame[y1:y2, x1:x2]

            # Detect keypoints and descriptors
            keypoints, descriptors = orb.detectAndCompute(roi, None)

            # Draw keypoints on the frame
            frame_with_keypoints = cv2.drawKeypoints(roi, keypoints, None, color=(0, 255, 0))

            # Orientation Estimation
            if keypoints:
                angles = [kp.angle for kp in keypoints]
                avg_angle = np.mean(angles)  # Average orientation of the cup
                cv2.putText(frame, f'Orientation: {avg_angle:.2f}', (x1, y1 - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f'{cls} {conf:.2f}', (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display the frame
    cv2.imshow('YOLO + ORB Keypoints', frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
