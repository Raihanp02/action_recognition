import cv2

class RecordVideo:
    def __init__(self, out_path, url_path, fps=30):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        cap = cv2.VideoCapture(url_path)
        ret, frame = cap.read()
        h, w = frame.shape[:2]
        size = (w, h)
        self.writer = cv2.VideoWriter(out_path, fourcc, fps, size)

    def write_frame(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()