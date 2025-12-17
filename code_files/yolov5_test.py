import torch

model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  # Small pre-trained model

# Test detection on a sample image
results = model('C:\\Users\\shafi\\OneDrive\\Documents\\EECE692\\assignments\\Project\\sample_images\\colour-psychology-of-paper-cup-advertising-scaled-2.jpg')
results.show()
