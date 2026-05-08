
from libs.tracking.sort_tracker import SortTracker
from people_detection import PeopleDetectionService
from action.slowfast_kinetics import ActionDetector
from tracker.info import TrackedInfoService
import cv2

class ActionPipeline:
    """
    Action recognition pipeline using SlowFast model on Kinetics dataset.
    """
    def __init__(self, detector_model = PeopleDetectionService(), action_model = ActionDetector(), tracked_info = TrackedInfoService(), tracker = SortTracker()):
        self.detector_model = detector_model
        self.action_model = action_model
        self.tracker = tracker
        self.tracked_info = tracked_info

        self.buffer = {}

    def process_frame(self, frame):
        detections = self.detector_model.detect(frame)
        detected_person = self.tracker.update(detections, None)

        self.buffer = {}

        for person in detected_person:
            x1, y1, x2, y2, obj_id, class_id, confidence_score = (
                int(person[0]),
                int(person[1]),
                int(person[2]),
                int(person[3]),
                int(person[4]),
                int(person[5]),
                person[6],
            )
            if y1>=y2 or x1>=x2:
                continue

            cropped_frame = frame[y1:y2, x1:x2]

            if cropped_frame.shape[0] ==0 or cropped_frame.shape[1]==0:
                continue

            resized_cropped = cv2.resize(
                cropped_frame,                # numpy array (H, W, C)
                (224, 224),         # (width, height)
                interpolation=cv2.INTER_LINEAR
            )

            if obj_id not in self.tracked_info.tracked_data:
                self.tracked_info.init_track_info(obj_id)

            self.tracked_info.update_prediction_info(obj_id, resized_cropped)
            temp_action = self._detect_actions(obj_id)
            if temp_action:
                self.tracked_info.add_data(obj_id, "action", temp_action)

            bbox = (x1, y1, x2, y2)
            action = self.tracked_info.get_tracked_info(obj_id).get("action", "")

            self.buffer[obj_id] = {
                "bbox": bbox,
                "action": action,
            }

        return self.buffer
    
    def _detect_actions(self, id, max_frames=32):
        info = self.tracked_info.get_tracked_info(id)
        frames = info["frame"]
        action = ""
        if len(frames) >= max_frames:
            action = self.action_model.detect(frames[-max_frames:])
            self.tracked_info.delete_frame(id)

        return action

    