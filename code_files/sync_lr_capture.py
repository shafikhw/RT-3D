import cv2
import threading
import time
import os
from queue import Queue

class CameraThread(threading.Thread):
    def __init__(self, cam_index, queue):
        super().__init__()
        self.cam = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        self.queue = queue
        self.running = True

        # Optimize camera settings
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cam.set(cv2.CAP_PROP_FPS, 30)
        self.cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual exposure
        self.cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus

    def run(self):
        while self.running:
            ret, frame = self.cam.read()
            timestamp = time.time()
            if ret:
                self.queue.put((frame, timestamp))

    def stop(self):
        self.running = False
        self.cam.release()

# Initialize threads and queues for left and right cameras
left_queue = Queue(maxsize=10)
right_queue = Queue(maxsize=10)

left_thread = CameraThread(0, left_queue)  # Replace 0 with left camera index
right_thread = CameraThread(1, right_queue)  # Replace 1 with right camera index

left_thread.start()
right_thread.start()

# Create directories to store captured images
left_dir = "assignments/Project/images/left"
right_dir = "assignments/Project/images/right"
os.makedirs(left_dir, exist_ok=True)
os.makedirs(right_dir, exist_ok=True)

print("Press 'c' to capture an image pair, or 'q' to quit.")
image_count = 0

while True:
    # Display frames if available
    if not left_queue.empty() and not right_queue.empty():
        left_frame, left_timestamp = left_queue.get()
        right_frame, right_timestamp = right_queue.get()
        # Check timestamp difference for synchronization
        if abs(left_timestamp - right_timestamp) < 0.01:  # Allowable time difference in seconds
            cv2.imshow("Left Camera", left_frame)
            cv2.imshow("Right Camera", right_frame)

    # Wait for keypress
    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):  # Capture synchronized images when 'c' is pressed
        if abs(left_timestamp - right_timestamp) < 0.01:
            left_filename = os.path.join(left_dir, f"left_{image_count:03d}.jpg")
            right_filename = os.path.join(right_dir, f"right_{image_count:03d}.jpg")

            # Save frames
            cv2.imwrite(left_filename, left_frame)
            cv2.imwrite(right_filename, right_frame)

            print(f"Saved: {left_filename}, {right_filename}")
            image_count += 1
        else:
            print("Skipped capture due to latency mismatch.")

    elif key == ord('q'):  # Quit the program when 'q' is pressed
        print("Exiting.")
        break

# Stop threads and release resources
left_thread.stop()
right_thread.stop()
left_thread.join()
right_thread.join()
cv2.destroyAllWindows()
