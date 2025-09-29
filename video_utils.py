# utils/video_utils.py

import cv2

class VideoWriter:
    """
    Simple wrapper around OpenCV VideoWriter.
    """
    def __init__(self, output_path, fps, width, height):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use mp4v for .mp4 output
        self.writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
