from roboflow import Roboflow
rf = Roboflow(api_key="ZYRPqRCsH2oRZXw7ezAS")
project = rf.workspace().project("paper-cups-einhd")
model = project.version(6).model

import cv2

left_cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)

while True:
    ret_left, frame_left = left_cam.read()

    if ret_left:
        #cv2.imshow("Left Camera", frame_left)
        print(model.predict(frame_left, confidence=40, overlap=30).json())

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

left_cam.release()
cv2.destroyAllWindows()

# infer on a local image
# print(model.predict("your_image.jpg", confidence=40, overlap=30).json())

# visualize your prediction
# model.predict("your_image.jpg", confidence=40, overlap=30).save("prediction.jpg")

# infer on an image hosted elsewhere
# print(model.predict("URL_OF_YOUR_IMAGE", hosted=True, confidence=40, overlap=30).json())