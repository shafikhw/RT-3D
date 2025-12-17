import cv2
import os

# Initialize left and right cameras
left_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
right_cam = cv2.VideoCapture(2, cv2.CAP_DSHOW)

# Define the desired specifications
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_RATE = 30

# Function to configure camera properties
def configure_camera(camera):
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, FRAME_RATE)

# Apply the same configurations to both cameras
configure_camera(left_cam)
configure_camera(right_cam)

# Check if cameras are opened successfully
if not left_cam.isOpened() or not right_cam.isOpened():
    print("Error: Unable to access cameras.")
    exit()

# Create directories to store captured images
left_dir = "assignments/Project/images/left"
right_dir = "assignments/Project/images/right"
os.makedirs(left_dir, exist_ok=True)
os.makedirs(right_dir, exist_ok=True)

print("Press 'c' to capture an image pair, or 'q' to quit.")

image_count = 0

while True:
    # Capture frames from both cameras
    ret_left, frame_left = left_cam.read()
    ret_right, frame_right = right_cam.read()

    if not ret_left or not ret_right:
        print("Error: Unable to capture frames.")
        break

    # Display the frames
    cv2.imshow("Left Camera", frame_left)
    cv2.imshow("Right Camera", frame_right)

    # Wait for keypress
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):  # Capture images when 'c' is pressed
        left_filename = os.path.join(left_dir, f"left_{image_count:03d}.jpg")
        right_filename = os.path.join(right_dir, f"right_{image_count:03d}.jpg")

        # Save the captured images
        cv2.imwrite(left_filename, frame_left)
        cv2.imwrite(right_filename, frame_right)

        print(f"Saved: {left_filename}, {right_filename}")
        image_count += 1

    elif key == ord('q'):  # Quit the program when 'q' is pressed
        print("Exiting.")
        break

# Release cameras and close windows
left_cam.release()
right_cam.release()
cv2.destroyAllWindows()
