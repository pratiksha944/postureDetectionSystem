
import cv2
import time
from ultralytics import YOLO


class PostureDetector:

    def __init__(self, model_path="yolo11n-pose.pt"):
        self.model = YOLO(model_path)
        print("YOLO Pose Model Loaded Successfully!")

    def capture_video(self):

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Camera could not be opened!")
            return

        print("Starting Multi-Person Tracking...")

        try:
            while True:

                start_time = time.time()

                ret, frame = cap.read()

                if not ret:
                    print("Unable to read camera frame!")
                    break

                results = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False
                )

                result = results[0]
                detections = []

                # Draw YOLO pose keypoints and skeleton
                if result.keypoints is not None:
                    frame = result.plot(boxes=False, labels=False)

                if (
                    result.boxes is not None
                    and result.keypoints is not None
                    and result.boxes.id is not None
                ):

                    boxes = result.boxes.xyxy.cpu().numpy()
                    track_ids = result.boxes.id.int().cpu().tolist()
                    confidences = result.boxes.conf.cpu().numpy()
                    keypoints_all = result.keypoints.data.cpu().numpy()

                    for box, track_id, confidence, keypoints in zip(
                        boxes, track_ids, confidences, keypoints_all
                    ):

                        x1, y1, x2, y2 = map(int, box)

                        # Create structured detection output
                        student_data = {
                            "student_id": int(track_id),
                            "keypoints": keypoints.tolist(),
                            "confidence": float(confidence),
                            "box": [x1, y1, x2, y2]
                        }

                        detections.append(student_data)

                        print("\nDetection Output:")
                        print(detections)

                        print(
                            f"Student ID: {track_id} | "
                            f"Confidence: {confidence:.2f} | "
                            f"Keypoints Shape: {keypoints.shape}"
                        )

                        # Draw bounding box
                        cv2.rectangle(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                        # Display tracking ID
                        cv2.putText(
                            frame,
                            f"Student ID: {track_id}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2
                        )

                end_time = time.time()

                elapsed_time = end_time - start_time

                fps = 1 / elapsed_time if elapsed_time > 0 else 0

                cv2.putText(
                    frame,
                    f"FPS: {fps:.2f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 0, 0),
                    2
                )

                cv2.imshow("Student Tracking System", frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":

    detector = PostureDetector()
    detector.capture_video()
