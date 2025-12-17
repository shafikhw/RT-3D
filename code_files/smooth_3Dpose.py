from roboflow import Roboflow
import cv2
import numpy as np
import time
import random
from threading import Thread
from queue import Queue

# Initialize Roboflow model
rf = Roboflow(api_key="ZYRPqRCsH2oRZXw7ezAS")
project = rf.workspace().project("paper-cups-einhd")
model = project.version(7).model

# Load stereo calibration data
calibration_data = np.load("stereo_calibration.npz")
cameraMatrix1 = calibration_data["cameraMatrix1"]
distCoeffs1 = calibration_data["distCoeffs1"]
cameraMatrix2 = calibration_data["cameraMatrix2"]
distCoeffs2 = calibration_data["distCoeffs2"]
R1 = calibration_data["R1"]
R2 = calibration_data["R2"]
projMatrix1 = calibration_data["P1"]
projMatrix2 = calibration_data["P2"]
Q = calibration_data["Q"]
T = calibration_data["T"]

# Open cameras
left_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
right_cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not left_cam.isOpened() or not right_cam.isOpened():
    print("Error: Unable to access cameras.")
    exit()

# Stereo rectification maps
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    cameraMatrix1, distCoeffs1, R1, projMatrix1, (640, 480), cv2.CV_16SC2
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    cameraMatrix2, distCoeffs2, R2, projMatrix2, (640, 480), cv2.CV_16SC2
)

# StereoSGBM parameters
min_disparity = 0
num_disparities = 16 * 6
block_size = 9
stereo_left = cv2.StereoSGBM_create(
    minDisparity=min_disparity,
    numDisparities=num_disparities,
    blockSize=block_size,
    P1=8 * 3 * block_size**2,
    P2=32 * 3 * block_size**2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=100,
    speckleRange=2
)

stereo_right = cv2.ximgproc.createRightMatcher(stereo_left)
wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo_left)
wls_filter.setLambda(8000.0)
wls_filter.setSigmaColor(1.5)

# Generate random colors for classes
class_colors = {}

def get_class_color(class_name):
    if class_name not in class_colors:
        class_colors[class_name] = (
            random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255),
        )
    return class_colors[class_name]

# Queues for smooth frame processing
frame_queue = Queue(maxsize=5)
prediction_queue = Queue(maxsize=5)

# Thread for performing predictions
def prediction_thread():
    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            prediction_result = model.predict(frame, confidence=40, overlap=30).json()
            prediction_queue.put((frame, prediction_result))

Thread(target=prediction_thread, daemon=True).start()

# FPS calculation
prev_time = 0

while True:
    ret_left, frame_left = left_cam.read()
    ret_right = right_cam.read()[0]

    if not ret_left or not ret_right:
        print("Error: Unable to capture frames.")
        break

    # Rectify frames
    rectified_left = cv2.remap(frame_left, left_map1, left_map2, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(frame_left, right_map1, right_map2, cv2.INTER_LINEAR)

    # Convert to grayscale
    gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)

    # Compute disparity maps
    disparity_left = stereo_left.compute(gray_left, gray_right).astype(np.float32) / 16.0
    disparity_right = stereo_right.compute(gray_right, gray_left).astype(np.float32) / 16.0
    filtered_disparity = wls_filter.filter(disparity_left, gray_left, disparity_map_right=disparity_right)
    filtered_disparity = np.clip(filtered_disparity, min_disparity, num_disparities)

    # Convert disparity to depth map
    baseline = np.linalg.norm(T)
    focal_length = projMatrix1[0, 0]
    valid_disparity = filtered_disparity > 0
    depth = np.zeros_like(filtered_disparity, dtype=np.float32)
    depth[valid_disparity] = (focal_length * baseline) / (filtered_disparity[valid_disparity] + 1e-6)

    # Send the rectified frame to prediction queue
    if not frame_queue.full():
        frame_queue.put(rectified_left.copy())

    # Retrieve prediction results if available
    if not prediction_queue.empty():
        predicted_frame, prediction_result = prediction_queue.get()

        for prediction in prediction_result["predictions"]:
            x = int(prediction["x"] - prediction["width"] / 2)
            y = int(prediction["y"] - prediction["height"] / 2)
            w = int(prediction["width"])
            h = int(prediction["height"])
            label = prediction["class"]
            confidence = prediction["confidence"]

            # Get center pixel depth
            x_center = x + w // 2
            y_center = y + h // 2
            z_depth = depth[y_center, x_center] if valid_disparity[y_center, x_center] else 0

            # Convert to 3D coordinates
            X = (x_center - projMatrix1[0, 2]) * z_depth / focal_length
            Y = (y_center - projMatrix1[1, 2]) * z_depth / focal_length
            Z = z_depth

            # Draw bounding box and label
            color = get_class_color(label)
            cv2.rectangle(predicted_frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label}: {confidence:.2f}, Pos: ({X:.2f}, {Y:.2f}, {Z:.2f})"
            cv2.putText(predicted_frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Display the prediction frame
        cv2.imshow("Left Camera - Object Detection with 3D Position", predicted_frame)

    # Display FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time
    cv2.putText(frame_left, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Display rectified left frame
    cv2.imshow("Left Camera - Live Feed", frame_left)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
