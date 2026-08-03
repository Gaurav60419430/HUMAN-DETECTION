{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 1,
   "id": "193d5963-9c98-4294-a009-51c45385e8dc",
   "metadata": {},
   "outputs": [],
   "source": [
    "import cv2\n",
    "import numpy as np\n",
    "import yaml\n",
    "from yaml.loader import SafeLoader\n",
    "\n",
    "class YoloPredictorONNX:\n",
    "    def __init__(self, yaml_path, onnx_path):\n",
    "        with open(yaml_path, 'r') as f:\n",
    "            self.data_yaml = yaml.load(f, Loader=SafeLoader)\n",
    "        self.labels = self.data_yaml['names']\n",
    "        self.num_classes = self.data_yaml['nc']\n",
    "        self.model = cv2.dnn.readNetFromONNX(onnx_path)\n",
    "        self.colors = self._generate_colors()\n",
    "\n",
    "    def _generate_colors(self):\n",
    "        np.random.seed(1)\n",
    "        return np.random.randint(1, 255, size=(self.num_classes, 3), dtype='uint8').tolist()\n",
    "\n",
    "    def predict(self, image_path, input_size=640, conf_threshold=0.4, nms_threshold=0.45):\n",
    "        image = cv2.imread(image_path)\n",
    "        image_h, image_w = image.shape[:2]\n",
    "        x_factor = image_w / input_size\n",
    "        y_factor = image_h / input_size\n",
    "        blob = cv2.dnn.blobFromImage(image, 1 / 255, (input_size, input_size), swapRB=True, crop=False)\n",
    "        self.model.setInput(blob)\n",
    "        preds = self.model.forward()\n",
    "        detections = preds[0]\n",
    "        boxes, confidences, class_ids = [], [], []\n",
    "        for detection in detections:\n",
    "            confidence = detection[4]\n",
    "            if confidence > conf_threshold:\n",
    "                class_scores = detection[5:]\n",
    "                class_id = np.argmax(class_scores)\n",
    "                class_confidence = class_scores[class_id]\n",
    "                if class_confidence > conf_threshold:\n",
    "                    cx, cy, w, h = detection[:4]\n",
    "                    left = int((cx - 0.5 * w) * x_factor)\n",
    "                    top = int((cy - 0.5 * h) * y_factor)\n",
    "                    width = int(w * x_factor)\n",
    "                    height = int(h * y_factor)\n",
    "                    boxes.append([left, top, width, height])\n",
    "                    confidences.append(float(confidence))\n",
    "                    class_ids.append(class_id)\n",
    "        indices = cv2.dnn.NMSBoxes(boxes, confidences, score_threshold=conf_threshold, nms_threshold=nms_threshold)\n",
    "        indices = indices.flatten() if len(indices) > 0 else []\n",
    "        for i in indices:\n",
    "            box = boxes[i]\n",
    "            x, y, w, h = box\n",
    "            color = self.colors[class_ids[i]]\n",
    "            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)\n",
    "            label = f\"{self.labels[class_ids[i]]}: {confidences[i]:.2f}\"\n",
    "            cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)\n",
    "        return image\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "2a7165f2-27ff-4601-916d-898cc08c29e9",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.13.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
