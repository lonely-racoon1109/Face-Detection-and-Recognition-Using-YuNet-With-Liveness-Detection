# Face Detection & Recognition Using YuNet With Liveness Detection

This project demonstrates a hybrid face recognition system combining deep learning-based YuNet detection and classical feature-based recognition with built-in liveness verification for anti-spoofing security. It can detect faces and recognize them by reading real-time video or live camera feed and comparing detected faces with stored images in the directory.

## Table of Contents
- [Project Structure](#project-structure)
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Installation](#installation)
- [Usage](#usage)
- [License](#license)
- [Acknowledgments](#acknowledgments)

## Project Structure
```bash
Face-Detection-and-Recognition-Using-YuNet-With-Liveness-Detection
├── student_faces/
├── face_detection_yunet_2023mar.onnx
├── demo.py
├── requirements.txt
├── le.pickle
├── liveness.keras
├── README.md
└── LICENSE
```

## Features
- Detects faces in real-time or from images/videos using **YuNet**.  
- Recognizes faces using **dlib** and **face_recognition** library.  
- Implements **liveness detection** to prevent spoofing attacks.  
- Can be integrated into attendance systems, security applications, or authentication systems.

## Technologies Used
- Python 3.x  
- OpenCV  
- dlib  
- face_recognition  
- YuNet  
- NumPy
- Keras
- Pickle

## Installation
Clone the repository:

```bash
git clone https://github.com/lonely-racoon1109/Face-Detection-and-Recognition-Using-YuNet-With-Liveness-Detection.git
cd Face-Detection-and-Recognition-Using-YuNet-With-Liveness-Detection
```
Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

pip install -r requirements.txt
```
## Usage

To run the real-time face detection and recognition:
```bash
python demo.py
```
## License
This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

## Acknowledgments
- [OpenCV](https://opencv.org/)
- [YuNet Face Detection Model](https://github.com/ShiqiYu/libfacedetection)
- [dlib library](http://dlib.net/)
- [face_recognition library](https://github.com/ageitgey/face_recognition)
- [Liveness detection with OpenCV](https://pyimagesearch.com/2019/03/11/liveness-detection-with-opencv/)
- Citation: Wu, W., Peng, H. & Yu, S. *YuNet: A Tiny Millisecond-level Face Detector.* Mach. Intell. Res. 20, 656–665 (2023). [https://doi.org/10.1007/s11633-023-1423-y](https://doi.org/10.1007/s11633-023-1423-y)
