from libs.tracking import DeepSORTTracker, SortTracker

class DeepSort:
    def __init__(self):
        self.tracker = DeepSORTTracker()

    def update(self, detections):
        return self.tracker.update(detections)
    
class SortTrackerWrapper:
    def __init__(self):
        self.tracker = SortTracker()

    def update(self, detections):
        temp = self.tracker.update(detections)

        tracks = []
        for t in temp:
            track = {
                "track_id": int(t[4]),
                "bbox": [int(coord) for coord in t[0:4]]
            }
            tracks.append(track)

        return tracks