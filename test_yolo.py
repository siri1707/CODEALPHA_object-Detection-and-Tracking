import torch

model_path = "C:/Users/Siri Bandi/OneDrive/Desktop/ObjectDetectionTracking/models/yolov5s.pt"
yolov5_repo_path = "C:/Users/Siri Bandi/OneDrive/Desktop/ObjectDetectionTracking/yolov5"

# Load YOLOv5 from local repo
model = torch.hub.load(
    yolov5_repo_path,
    'custom',
    path=model_path,
    source='local',
    force_reload=True
)

print("YOLOv5 loaded successfully!")
