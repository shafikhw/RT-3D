from roboflow import Roboflow
import cv2
import time
import random

rf = Roboflow(api_key="ZYRPqRCsH2oRZXw7ezAS") 
project = rf.workspace().project("paper-cups-einhd")
model = project.version(6).model

# Open the camera feed
left_cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)

class_colors = {}
frame_skip = 5  # Process every 5th frame
frame_count = 0

def get_class_color(class_name):
    if class_name not in class_colors:
        class_colors[class_name] = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255)
        )
    return class_colors[class_name]

prev_time = 0

while True:
    ret_left, frame_left = left_cam.read()

    if ret_left:
        frame_count += 1

        # Resize frame for faster processing
        resized_frame = cv2.resize(frame_left, (320, 240))

        if frame_count % frame_skip == 0:
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time) if prev_time else 0
            prev_time = curr_time

            # Run inference
            prediction_result = model.predict(resized_frame, confidence=40, overlap=30).json()

            # Draw bounding boxes
            for prediction in prediction_result['predictions']:
                x = int(prediction['x'] - prediction['width'] / 2) * 2  # Scale up to original resolution
                y = int(prediction['y'] - prediction['height'] / 2) * 2
                w = int(prediction['width']) * 2
                h = int(prediction['height']) * 2
                label = prediction['class']
                confidence = prediction['confidence']

                color = get_class_color(label)
                cv2.rectangle(frame_left, (x, y), (x + w, y + h), color, 2)
                text = f"{label}: {confidence:.2f}"
                cv2.putText(frame_left, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            cv2.putText(frame_left, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Show the frame
        cv2.imshow("Left Camera - Object Detection", frame_left)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
cv2.destroyAllWindows()
