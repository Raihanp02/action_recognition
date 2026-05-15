from ultralytics import YOLO
import numpy as np

class YOLOPoseExtractor:
    def __init__(self, model_path):
        self.model_path = YOLO(model_path)

    def extract_pose(self, image):
        results = self.model_path(image)

        for r in results:
            normalized_kp = r.keypoints.xyn
            absolute_kp = r.keypoints.xy
            conf_kp = r.keypoints.conf
            boxes = r.boxes.xyxy
            boxes_conf = r.boxes.conf

            boxes_confs = np.concatenate((boxes, boxes_conf[:, None]), axis=1)

            return {
                "normalized_keypoints": normalized_kp,
                "absolute_keypoints": absolute_kp,
                "keypoint_confidences": conf_kp,
                "bounding_boxes": boxes_confs
            }