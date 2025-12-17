import numpy as np

# Load the saved calibration parameters
calib_data = np.load("stereo_calibration.npz")

# Access individual parameters
cameraMatrix1 = calib_data["cameraMatrix1"]
distCoeffs1 = calib_data["distCoeffs1"]
cameraMatrix2 = calib_data["cameraMatrix2"]
distCoeffs2 = calib_data["distCoeffs2"]
R = calib_data["R"]
T = calib_data["T"]
Q = calib_data["Q"]


print("Camera Matrix 1:\n", cameraMatrix1)
print("\nDistortion Coefficients 1:\n", distCoeffs1)
print("\nCamera Matrix 2:\n", cameraMatrix2)
print("\nDistortion Coefficients 2:\n", distCoeffs2)
print("\nRotation Matrix (R):\n", R)
print("\nTranslation Vector (T):\n", T)
print("\nDisparity-to-Depth Mapping Matrix (Q):\n", Q)
