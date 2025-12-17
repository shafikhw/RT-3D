import cv2
import torch

# Load pre-trained YOLO model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Initialize cameras
left_cam = cv2.VideoCapture(2)
right_cam = cv2.VideoCapture(1)

while True:
    ret_left, frame_left = left_cam.read()

    if ret_left:
        # Perform detection
        gray_frame = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY) #improvement l1
        equalized_frame = cv2.equalizeHist(gray_frame) #improvement l2
        results = model(equalized_frame)
        results.render()  # Render the results on the frame

        # Show detection output
        cv2.imshow("Cup Detection", results.ims[0])

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
cv2.destroyAllWindows()
