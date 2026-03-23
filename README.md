# Real-Time Facial Emotion and Age Detection

A deep learning system that detects **facial emotions** and **estimates age** in real-time using CNNs, OpenCV, and DeepFace — built as part of a research project at Clark University.

## 📌 Overview

This project combines two computer vision tasks into a single real-time pipeline:

- **Age Estimation** — CNN trained on the UTKFace dataset (MAE regression)
- **Emotion Detection** — DeepFace library classifying 7 emotions: Happy, Sad, Angry, Surprised, Fearful, Disgusted, Neutral

The system processes live webcam input and overlays age + emotion predictions on detected faces in real time.

---

## 🗂️ Project Structure

```
facial-emotion-age-detection/
│
├── age_detection_model.h5       # Trained CNN model for age estimation
├── notebook.ipynb               # Full training + real-time inference notebook
├── README.md
├── requirements.txt
└── .gitignore
```

> **Note:** The UTKFace dataset (~125 MB zip) is NOT included in this repo due to size.  
> Download it from: https://susanqq.github.io/UTKFace/  
> Extract to `~/Downloads/archive/UTKFace/` before running the notebook.
> > 📥 **Download the model:** [age_detection_model.h5](https://github.com/KakashiShiren/facial-emotion-age-detection/releases/download/v1.0/age_detection_model.h5)

---

## 🧠 Model Architecture

### Age Estimation (Custom CNN)
- Input: 128×128 RGB images
- 4 × Conv2D blocks with BatchNorm, MaxPooling, and Dropout
- 2 × Dense layers (256 → 128 units, ReLU)
- Output: Single neuron (linear activation) for regression
- Loss: Mean Absolute Error (MAE)
- Optimizer: Adam (lr=0.001)

### Emotion Detection
- Library: [DeepFace](https://github.com/serengil/deepface)
- Backend: OpenCV face detector
- Output: 7 emotion classes

---

## 📦 Installation

### Prerequisites
- Python 3.8+
- Webcam (for real-time detection)

### Setup

```bash
git clone https://github.com/YOUR_USERNAME/facial-emotion-age-detection.git
cd facial-emotion-age-detection

pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Train the Age Model
Open `notebook.ipynb` and run all cells in **Cell 0**. Make sure the UTKFace dataset is available at:
```
~/Downloads/archive/UTKFace/
```
This will train the CNN and save `age_detection_model.h5`.

### 2. Run Real-Time Detection
Run **Cell 1** in the notebook, or use the function directly:

```python
from notebook import detect_age_and_emotion_live
detect_age_and_emotion_live()
```

Press **`q`** to quit the webcam window.

---

## 📊 Datasets

| Dataset | Purpose | Size | Source |
|--------|---------|------|--------|
| UTKFace | Age estimation | 20,000+ images | [Link](https://susanqq.github.io/UTKFace/) |
| FER-2013 | Emotion reference | 35,887 images | [Kaggle](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge) |

> Only UTKFace is used in training. FER-2013 is referenced in the research paper.

---

## 📈 Results

- **Age Model** performs best on subjects aged 20–50
- Larger errors observed for children (<10) and elderly (>60) — consistent with class imbalance in UTKFace
- **Emotion Detection** most accurately identifies Neutral and Happy expressions
- Real-time system runs at interactive frame rates via OpenCV + webcam

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| TensorFlow / Keras | CNN model training |
| OpenCV | Face detection + video capture |
| DeepFace | Emotion classification |
| NumPy / Matplotlib | Data processing + visualization |
| Scikit-learn | Train/test split, metrics |

---

## 📄 Research Paper

This project is documented in the accompanying research paper:  
**"Real-Time Facial Emotion and Age Detection from Facial Expressions"**  
Tarun Reddy Myaka & Zorif Tahasildar — Clark University, 2024

---

## ⚠️ Limitations

- Accuracy drops under poor lighting or occluded faces
- Age estimation is less reliable at age extremes due to dataset imbalance
- Real-time performance depends on available CPU/GPU

---

## 📝 License

This project is for academic and educational purposes.
