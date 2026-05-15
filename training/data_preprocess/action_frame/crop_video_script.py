
import cv2
import os

from pathlib import Path
from sklearn.base import defaultdict
from libs.tracking import DeepSORTTracker
from training.data_preprocess.action_frame.people_detection import PeopleDetectionService
from training.BASE_DIR import BASE_DIR

import uuid


class SaveCropped:
    def __init__(self, source, detector=PeopleDetectionService(), duration=3, tracker = DeepSORTTracker(), output_dir="crops"):
        self.source = source

        self.cap = cv2.VideoCapture(source)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.detector = detector
        self.tracker = tracker
        self.track_buffers = defaultdict(list)
        self.max_frames = int(self.fps * duration)
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def save_clip(self, track_id, frames, fps):
        os.makedirs((BASE_DIR / self.output_dir / Path(self.source).name), exist_ok=True)
        out_path = BASE_DIR / self.output_dir / Path(self.source).name / f"person_{track_id}_{str(uuid.uuid4())[:4]}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(out_path), fourcc, fps, (224, 224))

        for f in frames:
            out.write(f)

        out.release()
        print(f"Saved clip: {out_path}")

    def run(self):
        frame_idx = 0

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            detections = self.detector.detect(frame)        # your YOLO
            tracks = self.tracker.update(detections)

            for val in tracks:
                track_id = val.get("track_id")
                x1, y1, x2, y2 = map(int, (val.get("bbox")))

                # safety clamp
                x1, y1 = max(0,x1), max(0,y1)
                x2, y2 = min(self.width,x2), min(self.height,y2)

                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                crop = cv2.resize(crop, (224, 224))
                self.track_buffers[track_id].append(crop)

                if len(self.track_buffers[track_id]) >= self.max_frames:
                    self.save_clip(track_id, self.track_buffers[track_id], self.fps)
                    self.track_buffers[track_id].clear()
                
            for val in tracks:
                track_id = val.get("track_id")
                x1, y1, x2, y2 = map(int, (val.get("bbox")))

                # safety clamp
                x1, y1 = max(0,x1), max(0,y1)
                x2, y2 = min(self.width,x2), min(self.height,y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID: {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )
            frame_idx += 1

            cv2.imshow("Cropped Video Saver", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

