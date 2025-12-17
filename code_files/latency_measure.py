import cv2
import time

# Initialize the cameras
camera1 = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Adjust the index based on your setup
camera2 = cv2.VideoCapture(1, cv2.CAP_DSHOW)  # Adjust the index based on your setup

if not (camera1.isOpened() and camera2.isOpened()):
    print("Error: Unable to access one or both cameras.")
    exit()

try:
    while True:
        # Capture a frame from the first camera and note the time
        start_time = time.time()
        ret1, frame1 = camera1.read()

        if not ret1:
            print("Error: Unable to read frame from Camera 1.")
            break

        # Capture a frame from the second camera
        ret2, frame2 = camera2.read()

        if not ret2:
            print("Error: Unable to read frame from Camera 2.")
            break

        # Calculate latency
        end_time = time.time()
        latency = (end_time - start_time) * 1000  # Convert to milliseconds
        print(f"Latency between frames: {latency:.2f} ms")

        # Display the frames (optional)
        cv2.imshow('Camera 1', frame1)
        cv2.imshow('Camera 2', frame2)

        # Break on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Release resources
    camera1.release()
    camera2.release()
    cv2.destroyAllWindows()
