# Human Detection in Natural Disasters Using YOLOv5 and Streamlit

## Overview

Human Detection in Natural Disasters is an intelligent rescue-support system that uses the YOLOv5 object detection model and a Streamlit-based web interface to identify people in disaster-affected areas. The system can analyze images and videos captured by drones, surveillance cameras, or rescue teams to locate survivors quickly and accurately.

The project aims to assist emergency response teams during natural disasters such as earthquakes, floods, landslides, hurricanes, and wildfires by automating the process of human detection.

---

## Features

* Real-time human detection using YOLOv5.
* Support for image and video uploads.
* Interactive Streamlit web application.
* Bounding-box visualization for detected people.
* Confidence score display for each detection.
* Fast and lightweight inference.
* User-friendly interface for rescue teams.

---

## Technologies Used

* Python
* YOLOv5
* PyTorch
* OpenCV
* Streamlit
* NumPy
* Pandas
* PIL

---

## Project Architecture

1. User uploads an image or video through the Streamlit interface.
2. The uploaded file is preprocessed.
3. YOLOv5 performs object detection.
4. Human detections are filtered and displayed.
5. The output image or video is rendered with bounding boxes and confidence scores.

---

## Dataset

The model can be trained on publicly available datasets, including:

* COCO Dataset
* Drone imagery datasets
* Natural disaster image datasets
* Custom rescue datasets

The dataset should contain labeled images with human annotations in different disaster scenarios.

---

## Installation

### Clone the repository

```bash
git clone https://github.com/your-username/human-detection-disaster.git

cd human-detection-disaster
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Download YOLOv5

```bash
git clone https://github.com/ultralytics/yolov5
```

### Run the Streamlit application

```bash
streamlit run app.py
```

---

## Project Structure

```text
human-detection-disaster/

│── app.py
│── detect.py
│── requirements.txt
│── best.pt
│── README.md
│── images/
│── videos/
│── outputs/
└── yolov5/
```

---

## Streamlit Interface

The Streamlit application provides:

* Image upload functionality.
* Video upload functionality.
* Real-time detection results.
* Detection confidence scores.
* Download option for processed files.

---

## Model Training

Train YOLOv5 on your custom dataset:

```bash
python train.py \
--img 640 \
--batch 16 \
--epochs 100 \
--data data.yaml \
--weights yolov5s.pt
```

---

## Detection

Run inference on an image:

```bash
python detect.py \
--weights best.pt \
--source image.jpg
```

Run inference on a video:

```bash
python detect.py \
--weights best.pt \
--source video.mp4
```

---

## Applications

* Search and rescue operations.
* Disaster management.
* Drone-based surveillance.
* Flood rescue missions.
* Earthquake response.
* Wildfire monitoring.

---

## Future Improvements

* Thermal-camera integration.
* Live drone-stream support.
* GPS location tracking.
* Multi-person tracking.
* Mobile application support.
* Cloud deployment.

---

## Conclusion

This project combines the power of YOLOv5 and Streamlit to provide an efficient solution for detecting humans in disaster-affected regions. By automating survivor identification, rescue teams can respond faster and improve the chances of saving lives.

---

## Authors

Developed for research and disaster-management applications using computer vision and deep learning.
