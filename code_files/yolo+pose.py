import cv2
import torch
import numpy as np
import pandas as pd

# Load pre-trained YOLO model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Load stereo camera calibration parameters
calibration_data = np.load("stereo_calibration.npz")
cameraMatrix1 = calibration_data["cameraMatrix1"]
distCoeffs1 = calibration_data["distCoeffs1"]
cameraMatrix2 = calibration_data["cameraMatrix2"]
distCoeffs2 = calibration_data["distCoeffs2"]
R1 = calibration_data["R1"]
R2 = calibration_data["R2"]
P1 = calibration_data["P1"]
P2 = calibration_data["P2"]
Q = calibration_data["Q"]

# Initialize cameras
left_cam = cv2.VideoCapture(1)
right_cam = cv2.VideoCapture(0)

# Create StereoBM for disparity calculation
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=16 * 6,  # Must be divisible by 16
    blockSize=15,
    P1=8 * 3 * 15**2,
    P2=32 * 3 * 15**2,
)

while True:
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if ret_left and ret_right:
        # Rectify the frames
        map1_x, map1_y = cv2.initUndistortRectifyMap(cameraMatrix1, distCoeffs1, R1, P1, frame_left.shape[:2][::-1], cv2.CV_32FC1)
        map2_x, map2_y = cv2.initUndistortRectifyMap(cameraMatrix2, distCoeffs2, R2, P2, frame_right.shape[:2][::-1], cv2.CV_32FC1)

        rectified_left = cv2.remap(frame_left, map1_x, map1_y, cv2.INTER_LINEAR)
        rectified_right = cv2.remap(frame_right, map2_x, map2_y, cv2.INTER_LINEAR)

        # Perform detection
        gray_frame = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)  # Improvement L1
        equalized_frame = cv2.equalizeHist(gray_frame)  # Improvement L2
        results = model(equalized_frame)
        results.render()  # Render the results on the frame

        # Compute disparity map
        gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)
        disparity_map = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

        # Reproject to 3D
        points_3D = cv2.reprojectImageTo3D(disparity_map, Q)

        # Extract 3D positions for detected objects
        for detection in results.pandas().xyxy[0].itertuples():
            x1, y1, x2, y2, conf, cls = detection.xmin, detection.ymin, detection.xmax, detection.ymax, detection.confidence, detection.name

            # Extract region of interest (ROI) from disparity map
            roi = points_3D[int(y1):int(y2), int(x1):int(x2)]

            # Mask valid points
            valid_points = roi[roi[:, :, 2] > 0]

            if valid_points.size > 0:
                # Compute centroid of the valid points in ROI
                x, y, z = np.mean(valid_points, axis=(0, 1))
                print(f"3D Position of {cls}: x={x:.2f}, y={y:.2f}, z={z:.2f}")

        # Show detection output
        cv2.imshow("Cup Detection", results.ims[0])

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
