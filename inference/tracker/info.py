from typing import Dict

class TrackedInfoService:
    def __init__(self):
        self.tracked_data: Dict[int, any] = {}

    def init_track_info(self, tracked_id):
        data = {"tracked_id": tracked_id, "frame": []}
        self._safe_insert_limited(self.tracked_data, tracked_id, data, max_size=10)
    
    def get_tracked_info(self, person_id):
        return self.tracked_data.get(person_id, None)
    
    def update_prediction_info(self, id, frame):
        self.tracked_data[id]["frame"].append(frame)

    def add_data(self, id, key, value):
        self.tracked_data[id][key] = value

    def delete_frame(self,id):
        self.tracked_data[id]["frame"] = []
    
    def delete_track_info(self, tracked_id):
        if tracked_id in self.tracked_data:
            del self.tracked_data[tracked_id]

    def check_frame_length(self, id):
        return len(self.tracked_data[id]["frame"])
    
    def _safe_insert_limited(self, d, key, value, max_size):
        if key not in d and len(d) >= max_size:
            d.pop(next(iter(d)))  # remove oldest key
        d[key] = value