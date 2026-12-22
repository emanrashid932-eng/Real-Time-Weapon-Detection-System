# Real-Time Weapon Detection System

## Project Overview

The **Real-Time Weapon Detection System** is a computer vision project developed using C++, YOLOv8, OpenCV, and Python. The system uses a webcam to detect objects in real time and classify them as weapons or non-weapons.

When a weapon is detected, the system activates an audible alarm to provide an alert.

## Project Objectives

- Develop a real-time weapon detection application.
- Integrate a trained YOLOv8 model with C++ using ONNX.
- Detect and classify different objects through a webcam.
- Distinguish between weapon and non-weapon objects.
- Generate an automatic audio alarm when a weapon is detected.
- Maintain a history of detected objects.

## Technologies Used

- **C++** – Main application development.
- **Python** – YOLO model training and dataset preparation.
- **YOLOv8** – Object detection model.
- **OpenCV** – Image processing and webcam integration.
- **ONNX** – Model deployment and integration with C++.
- **Object-Oriented Programming (OOP)** – Software design concepts.

## Dataset Classes

The model was trained to detect eight classes:

| Class ID | Object |
|---|---|
| 0 | Knife |
| 1 | Handgun |
| 2 | Blade |
| 3 | Fork |
| 4 | Scissors |
| 5 | Sword |
| 6 | Other Tools |
| 7 | Screwdriver |

The application classifies the following as weapons:
- Knife
- Handgun
- Blade
- Scissors
- Sword

Fork, Other Tools, and Screwdriver are classified as non-weapons.

## Key Features

1. **Real-Time Detection:** Detects objects using a live webcam feed.
2. **Weapon Classification:** Identifies weapons and non-weapons.
3. **Automatic Alarm:** Activates an audible alarm when a weapon is detected.
4. **Detection Bounding Boxes:** Displays detected objects with colored bounding boxes.
5. **Confidence Scores:** Displays the detection confidence percentage.
6. **Detection History:** Saves detection records with timestamps.
7. **Live Detection Dashboard:** Displays the current detection status.

## Object-Oriented Programming Concepts

The project incorporates the four fundamental OOP concepts:

- Encapsulation
- Abstraction
- Inheritance
- Polymorphism

## Model Configuration

- Model: YOLOv8
- Input Image Size: 416 × 416
- Number of Classes: 8
- Confidence Threshold: 0.25
- NMS Threshold: 0.45
- Inference Device: CPU

## Project Structure

```text
Real-Time-Weapon-Detection-System/
│
├── weapon_detection_cpp.cpp
├── training_runs/
│   └── weapon8_targeted_v1/
│       └── weights/
│           └── best.onnx
│
├── screenshots/
│
├── README.md
└── .gitignore
```

## Requirements

- Windows operating system
- C++17 compatible compiler
- OpenCV with DNN module
- Trained YOLOv8 ONNX model
- Webcam
- Python environment for model training (optional when using the trained model)

## How to Run

1. Install and configure OpenCV.
2. Place the trained ONNX model in the required model directory.
3. Configure the OpenCV include and library paths.
4. Compile the C++ source code using a C++17-compatible compiler.
5. Run the generated executable.
6. Allow webcam access.
7. Press **Q** to close the application.

## Project Purpose

This project was developed as part of my Software Engineering learning journey to gain practical experience in C++, computer vision, machine learning, and real-time object detection.

## Author

**Eman Rashid**


---

*This project is developed for educational and demonstration purposes.*
## Project Demonstration

![Real-Time Weapon Detection System](<Real-Time Weapon Detection Demo.png>)
