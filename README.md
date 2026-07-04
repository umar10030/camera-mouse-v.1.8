# 🖐️ AI Gesture Mouse

Control your Windows computer using only your hand gestures through a webcam.

This project uses **MediaPipe Hand Landmarker**, **OpenCV**, and **PyAutoGUI** to create a smooth, low-latency virtual mouse with gesture recognition.

---

## ✨ Features

* 🖱️ Smooth cursor movement
* 👆 Left click using clutch gesture
* 🤏 Right click using pinch gesture
* 📜 Smooth scrolling
* 🔄 Alt + Tab gesture
* ⚡ Low-latency processing
* 🎯 Kalman Filter + EMA cursor smoothing
* 📐 Automatic hand calibration
* 🚀 Multi-threaded camera pipeline
* 🛑 Emergency ESC exit

---

## 🧠 Gesture Controls

| Gesture             | Action       |
| ------------------- | ------------ |
| Open Hand           | Move Cursor  |
| Make Fist (Release) | Left Click   |
| Pinch               | Scroll Mode  |
| Release Pinch       | Right Click  |
| Three Fingers Up    | Alt + Tab    |
| ESC Key             | Exit Program |

---

## 📦 Requirements

* Python 3.10+
* Webcam
* Windows 10/11

---

## 📥 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/gesture-mouse.git
```

Enter the project directory

```bash
cd gesture-mouse
```

Install the dependencies

```bash
pip install -r requirements.txt
```

Download the MediaPipe Hand Landmarker model (`hand_landmarker.task`) from the official MediaPipe models page and place it in the project root directory.

---

## ▶️ Running

```bash
python gesture_mouse.py
```

---

## 📂 Project Structure

```
gesture-mouse/
│
├── gesture_mouse.py
├── hand_landmarker.task
├── requirements.txt
├── LICENSE
├── README.md
└── .gitignore
```

---

## ⚙️ Technologies Used

* Python
* OpenCV
* MediaPipe
* NumPy
* PyAutoGUI
* Keyboard
* Multithreading

---

## 🚀 Performance

* 60 FPS camera support
* Kalman Filter stabilization
* Exponential Moving Average smoothing
* Gesture debouncing
* Scroll inertia
* Threaded frame capture
* Low-latency pipeline

---

## ⚠️ Notes

* Windows is recommended.
* A good quality webcam significantly improves tracking.
* Ensure adequate lighting for reliable gesture detection.
* Press **ESC** at any time to terminate the application.

---

## 📄 License

This project is licensed under the MIT License.

See the `LICENSE` file for details.
