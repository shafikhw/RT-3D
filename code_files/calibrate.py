import cv2
import numpy as np
import glob

# Settings for chessboard pattern (adjust size if needed)
chessboard_size = (9, 7)  # Number of internal corners in the chessboard
square_size = 0.025  # Size of a square in meters

# Prepare object points (3D points in real-world space)
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
objp *= square_size

# Arrays to store object points and image points from all images
objpoints = []  # 3D points in real-world space
imgpoints_left = []  # 2D points in left camera
imgpoints_right = []  # 2D points in right camera

# Capture calibration images or load pre-captured images
left_images = glob.glob('calibration_images/left/*.jpg')  # Update path as needed
right_images = glob.glob('calibration_images/right/*.jpg')

# Ensure the number of images match
if len(left_images) != len(right_images):
    print("Error: Mismatched number of images for left and right cameras.")
    exit()

for left_img_path, right_img_path in zip(left_images, right_images):
    # Read left and right images
    img_left = cv2.imread("assignments/Project/calibration_images/left")
    img_right = cv2.imread("assignments/Project/calibration_images/right")

    gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

    # Find chessboard corners
    ret_left, corners_left = cv2.findChessboardCorners(gray_left, chessboard_size, None)
    ret_right, corners_right = cv2.findChessboardCorners(gray_right, chessboard_size, None)

    if ret_left and ret_right:
        objpoints.append(objp)

        # Refine corner positions
        corners_left = cv2.cornerSubPix(
            gray_left, corners_left, (11, 11), (-1, -1),
            criteria=cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 0.001
        )
        corners_right = cv2.cornerSubPix(
            gray_right, corners_right, (11, 11), (-1, -1),
            criteria=cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 0.001
        )

        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)

# Camera calibration
ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
    objpoints, imgpoints_left, gray_left.shape[::-1], None, None
)
ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
    objpoints, imgpoints_right, gray_right.shape[::-1], None, None
)

# Stereo calibration
retval, cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_left, imgpoints_right,
    mtx_left, dist_left, mtx_right, dist_right, gray_left.shape[::-1],
    criteria=cv2.TermCriteria_EPS + cv2.TermCriteria_MAX_ITER, 30, 1e-6,
    flags=cv2.CALIB_FIX_INTRINSIC
)

# Stereo rectification
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    cameraMatrix1, distCoeffs1, cameraMatrix2, distCoeffs2, gray_left.shape[::-1], R, T
)

# Save calibration parameters
np.savez("stereo_calibration.npz",
         cameraMatrix1=cameraMatrix1, distCoeffs1=distCoeffs1,
         cameraMatrix2=cameraMatrix2, distCoeffs2=distCoeffs2,
         R=R, T=T, E=E, F=F, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)

print("Stereo calibration completed. Parameters saved.")
