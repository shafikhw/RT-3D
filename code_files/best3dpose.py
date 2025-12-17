import cv2
import numpy as np
import time
import random
from ultralytics import YOLO

# Initialize YOLO model
model_path = r"C:\Users\shafi\OneDrive\Documents\EECE692\assignments\Project\YOLOCOLAB\best.pt"
print("Loading YOLO model...")
try:
    model = YOLO(model_path)
    print("YOLO model loaded successfully.")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    exit()

# Load stereo calibration data
calibration_file = r"stereo_calibration.npz"
print("Loading stereo calibration data...")
try:
    calibration_data = np.load(calibration_file)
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
    print("Calibration data loaded successfully.")
except FileNotFoundError:
    print(f"Error: Calibration file '{calibration_file}' not found.")
    exit()
except KeyError as e:
    print(f"Error: Missing key in calibration data - {e}")
    exit()

# Open cameras
print("Accessing cameras...")
left_cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)
right_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not left_cam.isOpened():
    print("Error: Unable to access left camera (index 2).")
    exit()
if not right_cam.isOpened():
    print("Error: Unable to access right camera (index 1).")
    exit()
print("Cameras accessed successfully.")

# Initialize rectification maps
print("Initializing rectification maps...")
image_size = (640, 480)
try:
    left_map1, left_map2 = cv2.initUndistortRectifyMap(
        cameraMatrix1, distCoeffs1, R1, projMatrix1, image_size, cv2.CV_16SC2
    )
    right_map1, right_map2 = cv2.initUndistortRectifyMap(
        cameraMatrix2, distCoeffs2, R2, projMatrix2, image_size, cv2.CV_16SC2
    )
    print("Rectification maps initialized successfully.")
except Exception as e:
    print(f"Error initializing rectification maps: {e}")
    exit()

# Initialize StereoSGBM and WLS filter
print("Setting up StereoSGBM and WLS filter...")
min_disparity = 0
num_disparities = 16 * 6
block_size = 9

try:
    stereo_left = cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=5,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )

    stereo_right = cv2.ximgproc.createRightMatcher(stereo_left)
    wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo_left)
    wls_filter.setLambda(8000.0)
    wls_filter.setSigmaColor(1.5)
    print("StereoSGBM and WLS filter set up successfully.")
except AttributeError:
    print("Error: OpenCV ximgproc module is not available. Ensure you have installed opencv-contrib-python.")
    exit()
except Exception as e:
    print(f"Error setting up StereoSGBM and WLS filter: {e}")
    exit()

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

# FPS calculation
prev_time = time.time()

print("Starting main loop...")
while True:
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left:
        print("Warning: Unable to capture frame from left camera.")
        continue
    if not ret_right:
        print("Warning: Unable to capture frame from right camera.")
        continue

    # Rectify frames
    rectified_left = cv2.remap(frame_left, left_map1, left_map2, cv2.INTER_LINEAR)
    rectified_right = cv2.remap(frame_right, right_map1, right_map2, cv2.INTER_LINEAR)

    # Convert to grayscale
    gray_left = cv2.cvtColor(rectified_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(rectified_right, cv2.COLOR_BGR2GRAY)

    # Compute disparity maps
    disparity_left = stereo_left.compute(gray_left, gray_right).astype(np.float32) / 16.0
    disparity_right = stereo_right.compute(gray_right, gray_left).astype(np.float32) / 16.0
    filtered_disparity = wls_filter.filter(disparity_left, gray_left, disparity_map_right=disparity_right)
    filtered_disparity = np.clip(filtered_disparity, min_disparity, min_disparity + num_disparities)

    # Convert disparity to depth map
    baseline = np.linalg.norm(T)
    focal_length = projMatrix1[0, 0]
    valid_disparity = filtered_disparity > 0
    depth = np.zeros_like(filtered_disparity, dtype=np.float32)
    depth[valid_disparity] = (focal_length * baseline) / (filtered_disparity[valid_disparity] + 1e-6)

    # Perform prediction using YOLO model
    try:
        results = model.predict(rectified_left, conf=0.4, overlap=0.3)
    except Exception as e:
        print(f"Error during model prediction: {e}")
        continue  # Skip this frame

    for result in results:
        for box in result.boxes:
            # Extract bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            confidence = box.conf.cpu().numpy().item()
            class_id = int(box.cls.cpu().numpy().item())
            label = model.names[class_id]

            # Calculate width and height
            w = x2 - x1
            h = y2 - y1

            # Calculate center coordinates
            x_center = x1 + w // 2
            y_center = y1 + h // 2

            # Ensure coordinates are within image bounds
            x_center = np.clip(x_center, 0, depth.shape[1] - 1)
            y_center = np.clip(y_center, 0, depth.shape[0] - 1)

            # Get depth at center pixel
            z_depth = depth[y_center, x_center] if valid_disparity[y_center, x_center] else 0

            # Convert to 3D coordinates
            X = (x_center - projMatrix1[0, 2]) * z_depth / focal_length
            Y = (y_center - projMatrix1[1, 2]) * z_depth / focal_length
            Z = z_depth

            # Draw bounding box and label
            color = get_class_color(label)
            cv2.rectangle(rectified_left, (x1, y1), (x2, y2), color, 2)
            text = f"{label}: {confidence:.2f}, Pos: ({X:.2f}, {Y:.2f}, {Z:.2f})"
            cv2.putText(rectified_left, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Calculate and display FPS
    curr_time = time.time()
    elapsed_time = curr_time - prev_time
    fps = 1 / elapsed_time if elapsed_time > 0 else 0
    prev_time = curr_time
    cv2.putText(rectified_left, f"FPS: {fps:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Display results
    cv2.imshow("Left Camera - Object Detection with 3D Position", rectified_left)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting main loop.")
        break

# Release resources
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
print("Resources released and program terminated.")
