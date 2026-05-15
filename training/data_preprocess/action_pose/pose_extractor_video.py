import cv2
import numpy as np
from pathlib import Path

class PoseExtractorVideo:
    """ only for 1 action and 1 person in the video """

    def __init__(self, dataset_directory, pose_model, output_dir):
        self.dataset_directory = dataset_directory
        self.pose_model = pose_model
        self.output_dir = output_dir

    def run_directory(self):
        video_paths = list(Path(self.dataset_directory).rglob("*.mp4"))

        for video_path in video_paths:
            self.video_path = video_path
            self.video = cv2.VideoCapture(str(video_path))
            self.extract_pose_from_video()

    def extract_pose_from_video(self):
        result = []
        while self.video.isOpened():
            ret, frame = self.video.read()
            if not ret:
                break

            pose_data = self.pose_model.extract_pose(frame)

            if len(pose_data["normalized_keypoints"]) > 1: 
                raise ValueError("Detected multiple people")
            
            pose_data = self._preprocess_extracted(pose_data=pose_data)

            result.append(pose_data)

        self.video.release()

        seq = np.array(result, dtype=np.float32)
        self.save_result(seq)

    def _preprocess_extracted(self, pose_data):
        return np.column_stack(
                (pose_data["normalized_keypoints"], pose_data["keypoint_confidences"])
            ).flatten()


    def save_result(self, seq):
        np.save(Path(self.output_dir) / Path(self.video_path.name).with_suffix(".npy"), seq)