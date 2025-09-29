import torch

class YOLODetector:
    def __init__(self, model_path, yolov5_repo_path):
        self.model = torch.hub.load(
            yolov5_repo_path,    # local YOLOv5 folder (must contain hubconf.py)
            'custom',
            path=model_path,     # your .pt model
            source='local',      # force local load
            force_reload=True
        )

    def detect_objects(self, frame):
        results = self.model(frame)
        return results.xyxy[0].cpu().numpy()
