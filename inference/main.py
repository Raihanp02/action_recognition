from pipeline.action_pipeline import ActionPipeline
from action.slowfast_kinetics import ActionDetector
from tracker.info import TrackedInfoService
from visualizer.draw_bbox import DrawServices
from people_detection import PeopleDetectionService
from recorder.record import RecordVideo
import cv2

url = r"C:\Users\AQI\learning\slowfast\downloads\CVS thieves caught on camera in Maryland.mp4"  # Change to video file path for file input

pipeline = ActionPipeline()
drawservice = DrawServices()
recorder = RecordVideo("output_action_recognition.mp4", url_path=url, fps=30)

def main():
    cap = cv2.VideoCapture(url)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        tracked_info = pipeline.process_frame(frame)
        output_frame = drawservice.draw_from_tracked_info(frame, pipeline.buffer)

        cv2.imshow("Action Recognition", output_frame)
        recorder.write_frame(output_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    recorder.release()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()