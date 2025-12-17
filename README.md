# RT-3D: Real-Time 3D Detection

## Overview
This project implements a system for real-time 3D object detection using a stereo camera setup and the YOLO object detection model. By combining depth information derived from stereo disparity with 2D object bounding boxes from YOLO, the system estimates the 3D position (X, Y, Z coordinates) of detected objects relative to the camera.

## Requirements
- Python 3.x
- `opencv-python` (and `opencv-contrib-python` for `ximgproc` WLS filter)
- `numpy`
- `ultralytics` (YOLOv8)
- `roboflow` (for specific scripts)

## Usage
1.  **Calibration**: Ensure `stereo_calibration.npz` exists. If not, use `calibrate.py` or `calibrate_f.py`.
2.  **Run Main Detection**:
    ```bash
    python code_files/best3dpose.py
    ```

## File Documentation
The codebase is located in the `code_files` directory and contains the following files:

### Core Implementation
| File | Description |
|------|-------------|
| **`best3dpose.py`** | **Main application**. Real-time 3D object detection using local YOLO model and stereo depth. |
| **`3Dpose.py`** | Alternative main logic utilizing the Roboflow API for detection. |
| **`smooth_3Dpose.py`** | Variant of the main script that likely includes smoothing filters for stable 3D coordinates. |
| **`yolo+pose.py`** | Script combining YOLO detection with basic pose logic. |
| **`Trace.py`** | Object tracking demo; draws the path of detected objects on screen. |
| **`CupTrace.py`** | clear specific version of Trace.py tailored for tracking cups. |

### Calibration & Setup
| File | Description |
|------|-------------|
| **`calibrate.py`** | Standard camera calibration script using chessboard images. |
| **`calibrate_f.py`** | Likely a functional or alternative version of the calibration script. |
| **`left_right_chess.py`** | Utility to capture left/right images specifically for calibration. |
| **`calib_results.py`** | Script to analyze or display the results of calibration. |
| **`stereo_calibration.npz`** | Binary file storing the computed calibration matrices ($K_1, K_2, R, T$, etc.). |
| **`stereo_setup.ipynb`** | Notebook for initial stereo camera experimentation and setup. |
| **`stereo_setup.py`** | Python script version of the stereo setup notebook. |

### Testing & Utilities
| File | Description |
|------|-------------|
| **`test_cameras.py`** | Simple script to verify that both cameras can be opened and read. |
| **`latency_measure.py`** | Measures latency/delay between the two camera frames. |
| **`sync_lr_capture.py`** | Utility to capture synchronized frames from left and right cameras. |
| **`frameskip.py`** | Testing frame skipping behavior for performance or synchronization. |
| **`depth.py`, `depth2.py`** | Scripts for generating and visualizing depth maps without object detection. |
| **`monif.py`** | Monitoring utility (likely for frame rates or system stats). |

### YOLO & Model Experiments
| File | Description |
|------|-------------|
| **`whyYolov5.ipynb`** | Notebook analyzing the choice of YOLOv5/YOLO models. |
| **`YoloColab.py`** | Script likely related to running or training YOLO in Google Colab. |
| **`rt_roboflow.py`** | Real-time inference using Roboflow. |
| **`RTYolo_test.py`** | Real-time YOLO testing script. |
| **`yolov5_test.py`** | Basic test script for YOLOv5. |

### Other / Miscellaneous
| File | Description |
|------|-------------|
| **`best3dorientation.py`** | Experimental script to estimate 3D orientation in addition to position. |
| **`HFPS.py`** | High FPS (Frames Per Second) optimization or testing script. |
| **`op_square.py`** | OpenCV square detection test. |
| **`robocup.py`** | Likely logic specific to a RoboCup competition or similar scenario. |
| **`rt_sq.py`** | Real-time square detection test. |
| **`rl_specs_cap.py`** | Capture script for RL specs or specific data collection. |

## Results & Interpretation
Based on the code structure and reports, the system delivers:
- **Depth Estimation**: Uses StereoSGBM with a WLS filter to create high-quality disparity maps, converting them to depth ($Z$).
- **Object Recognition**: Identifies objects (e.g., cups, sports balls) using YOLO with high confidence.
- **3D Coordinate Mapping**: Successfully integrates the 2D bounding box center with the depth map to provide $(X, Y, Z)$ spatial coordinates in real-time.
- **Performance**: Capable of running at acceptable frame rates for real-time applications (monitored via `HFPS.py` or FPS counters in main scripts).
