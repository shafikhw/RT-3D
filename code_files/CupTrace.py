import cv2
from ultralytics import YOLO
import torch

# Path to your YOLO .pt model
MODEL_PATH = 'C:\\Users\\shafi\\OneDrive\\Documents\\EECE692\\assignments\\Project\\YOLOCOLAB\\best.pt'

# Initialize YOLO model
# The device can be 'cpu' or 'cuda' if a GPU is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = YOLO(MODEL_PATH)
model.to(device)

# Initialize webcam (0 is the default camera)
cap = cv2.VideoCapture(2,cv2.CAP_DSHOW)

# Check if webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Define colors for bounding boxes and traces
color = (0, 255, 0)  # Green for bounding boxes
trace_color = (255, 0, 0)  # Blue for trace lines

# Dictionary to store object trace paths
object_traces = {}

# Start the video loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Perform inference
    results = model.predict(source=frame, conf=0.4, save=False, device=device)

    # Parse results
    current_frame_objects = []  # Keep track of detected objects in the current frame
    for result in results:
        boxes = result.boxes  # Bounding boxes for this image
        for box in boxes:
            # Extract bounding box coordinates
            # Convert tensor to list before mapping to int
            x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy().flatten())

            # Calculate center of the bounding box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Extract confidence and class
            conf = box.conf.cpu().item()
            cls_idx = int(box.cls.cpu().item())
            cls = model.names[cls_idx] if model.names else str(cls_idx)

            label = f'{cls} {conf:.2f}'

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Put label above the bounding box
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Update trace paths
            object_id = f"{cls}_{cls_idx}"  # Use class name and index as object ID
            current_frame_objects.append(object_id)
            if object_id not in object_traces:
                object_traces[object_id] = []

            # Append the current center to the object's trace path
            object_traces[object_id].append((center_x, center_y))

    # Remove traces for objects no longer in the frame
    for obj_id in list(object_traces.keys()):
        if obj_id not in current_frame_objects:
            del object_traces[obj_id]

    # Draw trace lines for each object
    for obj_id, trace in object_traces.items():
        if len(trace) > 1:
            for i in range(1, len(trace)):
                cv2.line(frame, trace[i - 1], trace[i], trace_color, 2)

    # Display the resulting frame
    cv2.imshow('YOLO Webcam', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
