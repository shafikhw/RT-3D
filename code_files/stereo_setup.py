import cv2
import numpy as np

# Initialize left and right cameras
left_cam = cv2.VideoCapture(2)  
right_cam = cv2.VideoCapture(1)  

# Check if cameras are opened successfully
if not left_cam.isOpened() or not right_cam.isOpened():
    print("Error: Unable to open cameras.")
    exit()

# Parameters for StereoSGBM
min_disparity = 0
num_disparities = 16 * 10  # Must be divisible by 16
block_size = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disparity,
    numDisparities=num_disparities,
    blockSize=block_size,
    P1=8 * 3 * block_size ** 2,  # Control smoothness
    P2=32 * 3 * block_size ** 2,  # Control smoothness
    disp12MaxDiff=1,
    uniquenessRatio=15,
    speckleWindowSize=100,
    speckleRange=2,
    preFilterCap=63,
)

# Camera parameters (Replace with calibrated values)
focal_length = 700  # Example; use actual calibration value
baseline = 0.1  # Distance between cameras in meters
cx, cy = 320, 240  # Example; use actual image center coordinates

while True:
    # Capture frames
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        print("Error: Unable to capture frames.")
        break

    # Convert to grayscale for disparity calculation
    gray_left = cv2.cvtColor(frame_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(frame_right, cv2.COLOR_BGR2GRAY)

    # Compute disparity map
    disparity = stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

    # Convert disparity to depth
    depth = (focal_length * baseline) / (disparity + 1e-6)  # Add epsilon to avoid division by zero

    # Normalize disparity map for visualization
    disparity_visual = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    depth_visual = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


    # Display results
    cv2.imshow("Left Camera", frame_left)
    cv2.imshow("Right Camera", frame_right)
    cv2.imshow("Disparity Map", disparity_visual)
    cv2.imshow("Depth Map", depth_visual)


    # Exit loop when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
