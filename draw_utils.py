# utils/draw_utils.py

import cv2

def draw_bboxes(frame, tracks):
    """
    Draw bounding boxes and tracking IDs on the frame.

    Args:
        frame: OpenCV image
        tracks: list of tracked objects in format [x1, y1, x2, y2, track_id, class_id, conf]
    """
    for track in tracks:
        x1, y1, x2, y2, track_id, class_id, conf = track
        # Draw bounding box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        # Draw label
        label = f"ID:{track_id} Class:{class_id} Conf:{conf:.2f}"
        cv2.putText(frame, label, (int(x1), int(y1)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
