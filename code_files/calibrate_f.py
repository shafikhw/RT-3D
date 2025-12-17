import cv2
import numpy as np
import glob
import sys

# Settings for chessboard pattern 
chessboard_size = (8, 6)  # Number of internal corners in the chessboard
square_size = 0.025  # Size of a square in meters

# Prepare object points (3D points in real-world space)
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

# Arrays to store object points and image points from all images
objpoints = []  # 3D points in real-world space
imgpoints_left = []  # 2D points in left camera
imgpoints_right = []  # 2D points in right camera

# Define termination criteria for cornerSubPix
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# Capture calibration images or load pre-captured images
left_images = glob.glob('assignments\Project\calibration_images\left\*.jpg')
right_images = glob.glob(r'assignments\Project\calibration_images\right\*.jpg')

# Ensure the number of images match
if len(left_images) != len(right_images):
    print("Error: Mismatched number of images for left and right cameras.")
    sys.exit(1)

print(f"Found {len(left_images)} image pairs for calibration.")

# Counter for successfully processed image pairs
successful_pairs = 0

for left_img_path, right_img_path in zip(left_images, right_images):
    # Read left and right images
    img_left = cv2.imread(left_img_path)
    img_right = cv2.imread(right_img_path)

    if img_left is None:
        print(f"Warning: Unable to load image {left_img_path}. Skipping this pair.")
        continue
    if img_right is None:
        print(f"Warning: Unable to load image {right_img_path}. Skipping this pair.")
        continue

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
    ret_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)

    if ret_left and ret_right:
        # Refine corner positions
        corners_left = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1), criteria
        )
        corners_right = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1), criteria
        )

        objpoints.append(objp)
        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)
        successful_pairs += 1

        # Optionally, draw and display the corners
        img_left_drawn = cv2.drawChessboardCorners(img_left, chessboard_size, corners_left, ret_left)
        img_right_drawn = cv2.drawChessboardCorners(img_right, chessboard_size, corners_right, ret_right)
        cv2.imshow('Left Image', img_left_drawn)
        cv2.imshow('Right Image', img_right_drawn)
        cv2.waitKey(500)
        print(f"Sucess: Chessboard  detected in pair {left_img_path} and {right_img_path}.")
    else:
        print(f"Warning: Chessboard couldn't be detected in pair {left_img_path} and {right_img_path}.")

print(f"Successfully detected chessboard in {successful_pairs} out of {len(left_images)} pairs.")

if successful_pairs == 0:
    print("Error: No valid image pairs for calibration.")
    sys.exit(1)


print("Starting single-camera calibration for the left camera...")

# Camera calibration for left camera
ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
    objpoints, imgpoints_left, gray_left.shape[::-1], None, None, flags = cv2.CALIB_USE_LU
)

if not ret_left:
    print("Error: Left camera calibration failed.")
    sys.exit(1)

print("Starting single-camera calibration for the right camera...")

# Camera calibration for right camera
ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
    objpoints, imgpoints_right, gray_right.shape[::-1], None, None, flags = cv2.CALIB_USE_LU
)
if not ret_right:
    print("Error: Right camera calibration failed.")
    sys.exit(1)

print("Starting stereo calibration...")

# Stereo calibration
flags = cv2.CALIB_FIX_INTRINSIC  + cv2.CALIB_USE_LU
stereo_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-6)

retval, cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    mtx_left, dist_left, mtx_right, dist_right, gray_left.shape[::-1],
    criteria=stereo_criteria, flags=flags
)

if not retval:
    print("Error: Stereo calibration failed.")
    sys.exit(1)

print("Stereo calibration successful.")

# Stereo rectification
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, gray_left.shape[::-1], R, T
)

print("Stereo rectification successful.")

# Save calibration parameters
np.savez("stereo_calibration.npz",
         cameraMatrix1=cameraMatrix1, distCoeffs1=distCoeffs1,
         cameraMatrix2=cameraMatrix2, distCoeffs2=distCoeffs2,
         R=R, T=T, E=E, F=F, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)

print("Stereo calibration completed. Parameters saved to 'stereo_calibration.npz'.")
