# main.py

import os
import cv2
import yaml
from utils.detection_utils import YOLODetector
from utils.draw_utils import draw_bboxes
from utils.video_utils import VideoWriter
from utils.deep_sort import DeepSort  # Make sure you have a Deep SORT implementation

# -----------------------
# Load config.yaml
# -----------------------
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Paths and settings from config
model_path = config['model_path']
yolov5_repo_path = config['yolov5_repo_path']
video_source = config['video_source']
save_output = config.get('save_output', True)
output_video_path = config.get('output_video_path', "output/videos/output_video.mp4")
output_log_path = config.get('output_log_path', "output/logs/tracking_log.csv")
show_video = config.get('show_video', True)
draw_bboxes_flag = config.get('draw_bboxes', True)

# Tracker parameters
tracker_max_age = config.get('tracker_max_age', 30)
tracker_min_hits = config.get('tracker_min_hits', 3)
tracker_iou_threshold = config.get('tracker_iou_threshold', 0.3)

# -----------------------
# Create output folders if they don't exist
# -----------------------
os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
os.makedirs(os.path.dirname(output_log_path), exist_ok=True)
print("[INFO] Output folders created or already exist.")

# -----------------------
# Initialize YOLO detector
# -----------------------
detector = YOLODetector(model_path=model_path, yolov5_repo_path=yolov5_repo_path)

# -----------------------
# Initialize Deep SORT tracker
# -----------------------
tracker = DeepSort(max_age=tracker_max_age,
                   min_hits=tracker_min_hits,
                   iou_threshold=tracker_iou_threshold)

# -----------------------
# Open video source
# -----------------------
cap = cv2.VideoCapture(video_source)
if not cap.isOpened():
    raise ValueError(f"Unable to open video source: {video_source}")

# Video writer
if save_output:
    video_writer = VideoWriter(output_video_path, cap.get(cv2.CAP_PROP_FPS),
                               int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                               int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
else:
    video_writer = None

# -----------------------
# Process video frames
# -----------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # -------------------
    # Detect objects
    # -------------------
    detections = detector.detect_objects(frame)  # returns list of [x1, y1, x2, y2, conf, class_id]

    # -------------------
    # Update tracker
    # -------------------
    tracks = tracker.update(detections, frame)  # returns list of tracked objects with IDs

    # -------------------
    # Draw bounding boxes and IDs
    # -------------------
    if draw_bboxes_flag:
        draw_bboxes(frame, tracks)

    # -------------------
    # Show video
    # -------------------
    if show_video:
        cv2.imshow("Object Detection & Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # -------------------
    # Save output video
    # -------------------
    if save_output:
        video_writer.write(frame)

# -----------------------
# Release resources
# -----------------------
cap.release()
if save_output:
    video_writer.release()
cv2.destroyAllWindows()
print("[INFO] Processing complete. Output saved.")
