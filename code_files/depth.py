import cv2
import numpy as np

# Load calibration data
calibration_data = np.load("stereo_calibration.npz")
cameraMatrix1 = calibration_data["cameraMatrix1"]
distCoeffs1 = calibration_data["distCoeffs1"]
cameraMatrix2 = calibration_data["cameraMatrix2"]
distCoeffs2 = calibration_data["distCoeffs2"]
R = calibration_data["R"]
T = calibration_data["T"]
R1 = calibration_data["R1"]
R2 = calibration_data["R2"]
P1 = calibration_data["P1"]
P2 = calibration_data["P2"]
Q = calibration_data["Q"]

# Initialize cameras
left_cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)
right_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not left_cam.isOpened() or not right_cam.isOpened():
    print("Error: Unable to access cameras.")
    exit()

# Stereo rectification maps
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    cameraMatrix1, distCoeffs1, R1, P1, (640, 480), cv2.CV_16SC2
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    cameraMatrix2, distCoeffs2, R2, P2, (640, 480), cv2.CV_16SC2
)

# StereoSGBM parameters for disparity computation
min_disparity = 0
num_disparities = 16 * 5  # Must be divisible by 16
block_size = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disparity,
    numDisparities=num_disparities,
    blockSize=block_size,
    P1=8 * 3 * block_size ** 2,
    P2=32 * 3 * block_size ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=15,
    speckleWindowSize=100,
    speckleRange=2,
    preFilterCap=63,
)

while True:
    # Capture frames from both cameras
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        print("Error: Unable to capture frames.")
        break

    # Rectify frames
    rectified_left = cv2.remap(frame_left, left_map1, left_map2, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(frame_right, right_map1, right_map2, cv2.INTER_LINEAR)

    # Convert to grayscale for disparity computation
    gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)

    # Compute disparity map
    disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

    # Convert disparity to depth map
    baseline = np.linalg.norm(T)  # Distance between cameras
    #print(baseline)
    focal_length = P1[0, 0]  # Focal length from projection matrix
    depth = (focal_length * baseline) / (disparity + 1e-6)  # Avoid division by zero

    # Normalize disparity for visualization
    disparity_visual = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth_visual = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    # Display results
    cv2.imshow("Rectified Left", rectified_left)
    cv2.imshow("Rectified Right", rectified_right)
    cv2.imshow("Disparity Map", disparity_visual)
    cv2.imshow("Depth Map", depth_visual)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release cameras and close windows
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
