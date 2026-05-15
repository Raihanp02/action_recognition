from training.data_preprocess.action_frame.crop_video_script import SaveCropped
from tracking import DeepSort, SortTrackerWrapper
from training.data_preprocess.action_frame.people_detection import PeopleDetectionService

def main():
    video_source = r"C:\Users\AQI\learning\slowfast\downloads\Tesco Stores Security Look On Hapless As Thieves Help Themselves. #uk #thieves #shoplifting.mp4"  # Replace with your video source
    crop_saver = SaveCropped(source=video_source, 
                             tracker=SortTrackerWrapper(), 
                             detector = PeopleDetectionService(model_path=r"C:\Users\AQI\learning\slowfast\training\libs\models\yolo11s.onnx"), 
                             duration=3, 
                             output_dir="training/crops")
    crop_saver.run()

main()