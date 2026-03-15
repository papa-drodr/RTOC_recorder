## 🤔RTOC Recorder _ Real-Time Object Classifier Recorder🤔
**RTOC Recoder** is a Python pipeline that utilizes PyTorch's pre-trained ResNet18 deep learning model and OpenCV to recognize objects within a specific Region of Interest (ROI) in real-time CCTV footage (RTSP stream) and record the analyzed output.

## 💡 Motivation

The primary reason for developing **RTOC Recorder** was to establish a consistent environment for evaluating and comparing the performance of different deep learning models. 

By utilizing the same Region of Interest (ROI) on the exact same real-time CCTV footage, this tool allows for objective side-by-side comparisons of various models (e.g., ResNet18 vs. YOLO) under identical visual conditions.

## ❗Features  
- ### Real-time object classification
    * Crops the image inside a designated target box in real-time and analyzes it using the ResNet18 model.
    * Intuitively visualizes the predicted object's label and probability (%) directly on the screen.
        ![image](img/label_score.png)
- ### Dynamic Movable ROI
    * Instead of processing the entire frame, use the keyboard keys (W, A, S, D) 
    * to move the target box and focus on a specific area, significantly improving analysis efficiency and accuracy.
        ![image](img/test.png)
- ### Video Recording
    * Automatically creates a Record_file directory.
    * Saves the footage safely with a timestamp format (cctv_YYYYMMDD_HHMMSS.avi) to prevent overwriting previous files.
    * Displays the current operating status (PREVIEW / REC) on the screen in real-time. 
       ![image](img/record.png) ![image](img/record_file_img.png)
---

## 📱 Usage
1. Clone this repository or download the source code.
2. Run the python script in your terminal or command prompt:
    ```Bash
    python main.py
    ```
3. The viewer window will appear once the CCTV stream is successfully connected. (Note: Initial connection may take a few seconds depending on the stream status.)
--- 

## 🎮 Controls

|Key|Action|
| :---: | :--- |
|**W / A / S / D**|Moves the target analysis box (red rectangle) Up/Left/Down/Right.|
|**Spacebar**|Toggles screen recording (Start/Stop).|
|**ESC**|Safely closes the program and releases resources.|
---

## 📁 Directory Structure
Recorded files are automatically saved in the Record_file directory within the project folder using the .avi extension (XVID codec).

```text
📦 project_folder
 ┣ 📜 main.py
 ┣ 📜 README.md
 ┣ 📂 img
 ┗ 📂 Record_file
   ┣ 📜 cctv_20260315_141024.avi
   ┗ 📜 cctv_20260315_141505.avi
```
## 📚 Tech Stack & APIs Used
    ** this chapter used AI **
* **[OpenCV](https://opencv.org/) (`cv2`)**: Used for real-time video stream connection (`VideoCapture`), image manipulation (cropping ROI, color conversion), rendering UI elements (drawing bounding boxes, circles, and text), and exporting the final recorded video (`VideoWriter`).
* **[PyTorch](https://pytorch.org/) (`torch`)**: Powers the core deep learning inference engine. Utilizes `torch.no_grad()` for memory-efficient forward passes and tensor operations like `softmax` and `topk` to calculate prediction probabilities.
* **[Torchvision](https://pytorch.org/vision/stable/index.html)**: Provides the pre-trained **ResNet18** architecture (`resnet18`, `ResNet18_Weights`) and handles the image preprocessing pipeline (`transforms.Compose`, `Resize`, `Normalize`) to properly format the input frames for the model.
* **Python Built-in Libraries (`os`, `datetime`)**: Manages dynamic directory creation and generates unique timestamp-based filenames to safely save the recorded videos without overwriting.



## To-Do (Future Improvements)
- [ ] Integrate a custom fine-tuned CNN model.
- [ ] Replace ResNet18 with Object Detection models (e.g., YOLO) for multi-object tracking and recognition.
- [ ] load record video and compare the performance of different deep learning models