from roboflow import Roboflow
import cv2
import time
import random
import threading

# Initialize Roboflow model
rf = Roboflow(api_key="ZYRPqRCsH2oRZXw7ezAS") 
project = rf.workspace().project("paper-cups-einhd")
model = project.version(7).model

# Open the camera feed
left_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)

# Generate random colors for each class
class_colors = {}

def get_class_color(class_name):
    if class_name not in class_colors:
        # Assign a random color to a new class
        class_colors[class_name] = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
    return class_colors[class_name]

# Thread-safe variable to store the latest frame
latest_frame = None
stop_thread = False

def capture_frames():
    """Background thread to capture frames."""
    global latest_frame, stop_thread
    while not stop_thread:
        ret, frame = left_cam.read()
        if ret:
            latest_frame = cv2.resize(frame, (640, 480))  # Resize for faster processing

# Start frame capture thread
capture_thread = threading.Thread(target=capture_frames)
capture_thread.start()

# Start FPS calculation
prev_time = 0

while True:
    if latest_frame is not None:
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        # Perform prediction on the latest frame
        prediction_result = model.predict(latest_frame, confidence=40, overlap=30).json()

        # Draw bounding boxes on the frame
        for prediction in prediction_result['predictions']:
            x = int(prediction['x'] - prediction['width'] / 2)
            y = int(prediction['y'] - prediction['height'] / 2)
            w = int(prediction['width'])
            h = int(prediction['height'])
            label = prediction['class']
            confidence = prediction['confidence']

            # Get a unique color for the class
            color = get_class_color(label)

            # Draw rectangle
            cv2.rectangle(latest_frame, (x, y), (x + w, y + h), color, 2)
            
            # Add label and confidence
            text = f"{label}: {confidence:.2f}"
            cv2.putText(latest_frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Display FPS on the frame
        cv2.putText(latest_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display the frame with bounding boxes
        cv2.imshow("Left Camera - Object Detection", latest_frame)

    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        stop_thread = True
        break

# Release resources
capture_thread.join()
left_cam.release()
cv2.destroyAllWindows()
