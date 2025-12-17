from roboflow import Roboflow
import cv2

# Initialize Roboflow model
rf = Roboflow(api_key="ZYRPqRCsH2oRZXw7ezAS") 
project = rf.workspace().project("paper-cups-einhd")
model = project.version(7).model

# Open the camera feed
left_cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)

while True:
    ret_left, frame_left = left_cam.read()

    if ret_left:
        # Perform prediction on the current frame
        prediction_result = model.predict(frame_left, confidence=40, overlap=30).json()
        
        # Draw bounding boxes on the frame
        for prediction in prediction_result['predictions']:
            x = int(prediction['x'] - prediction['width'] / 2)
            y = int(prediction['y'] - prediction['height'] / 2)
            w = int(prediction['width'])
            h = int(prediction['height'])
            label = prediction['class']
            confidence = prediction['confidence']

            # Draw rectangle
            cv2.rectangle(frame_left, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add label and confidence
            text = f"{label}: {confidence:.2f}"
            cv2.putText(frame_left, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Display the frame with bounding boxes
        cv2.imshow("Left Camera - Object Detection", frame_left)

    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
left_cam.release()
cv2.destroyAllWindows()
