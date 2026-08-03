import cv2
import numpy as np
import yaml
from yaml.loader import SafeLoader
import time

class YoloPredictorONNX:
    def __init__(self, yaml_path, onnx_path):
        # Load the YAML file for class labels and other metadata
        with open(yaml_path, 'r') as f:
            self.data_yaml = yaml.load(f, Loader=SafeLoader)

        self.labels = self.data_yaml['names']  # Class labels
        self.num_classes = self.data_yaml['nc']  # Number of classes
        
        # Load the YOLO model from ONNX file
        self.model = cv2.dnn.readNetFromONNX(onnx_path)
        
        # Generate unique colors for each class
        self.colors = self._generate_colors()

    def _generate_colors(self):
        np.random.seed(1)
        return np.random.randint(1, 255, size=(self.num_classes, 3), dtype='uint8').tolist()

    def predict(self, image, input_size=640, conf_threshold=0.4, nms_threshold=0.45):
        """Performs object detection on an image."""
        if isinstance(image, str):
            image = cv2.imread(image)  # Read image from path if a path is provided

        image_h, image_w = image.shape[:2]
        x_factor = image_w / input_size
        y_factor = image_h / input_size

        blob = cv2.dnn.blobFromImage(image, 1 / 255, (input_size, input_size), swapRB=True, crop=False)
        self.model.setInput(blob)

        # Get predictions from the ONNX model
        preds = self.model.forward()

        detections = preds[0]
        boxes = []
        confidences = []
        class_ids = []

        # Process each detection
        for detection in detections:
            confidence = detection[4]  # Object confidence score
            if confidence > conf_threshold:
                class_scores = detection[5:]
                class_id = np.argmax(class_scores)
                class_confidence = class_scores[class_id]

                if class_confidence > conf_threshold:
                    cx, cy, w, h = detection[:4]
                    left = int((cx - 0.5 * w) * x_factor)
                    top = int((cy - 0.5 * h) * y_factor)
                    width = int(w * x_factor)
                    height = int(h * y_factor)

                    boxes.append([left, top, width, height])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Apply Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
        indices = indices.flatten() if len(indices) > 0 else []

        for i in indices:
            box = boxes[i]
            x, y, w, h = box
            color = self.colors[class_ids[i]]

            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            label = f"{self.labels[class_ids[i]]}: {confidences[i]:.2f}"
            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        return image

    def predict_video(self, video_path, output_path='output_video.avi', input_size=640, conf_threshold=0.4, nms_threshold=0.45):
        """Performs object detection on a video."""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties and set up output
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            start_time = time.time()
            predicted_frame = self.predict(frame, input_size, conf_threshold, nms_threshold)
            fps = 1.0 / (time.time() - start_time)

            # Display FPS on the frame
            cv2.putText(predicted_frame, f'FPS: {fps:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Write the frame to output
            out.write(predicted_frame)

            # Show the frame
            cv2.imshow('YOLO Video Detection', predicted_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
                break

        # Release resources
        cap.release()
        out.release()
        cv2.destroyAllWindows()
