# Real-Time Facial Emotion and Age Detection

This project estimates facial age with a custom CNN and detects facial emotion in real time with DeepFace and OpenCV.

## Overview

- Age estimation uses a CNN trained on the UTKFace dataset as a regression task.
- Emotion detection uses DeepFace to classify emotions from each detected face.
- A webcam pipeline overlays both predictions on live video frames.

## Project Structure

```text
Facial_AgeEmotionDetection/
|-- facial_age.py              # Script entry point for training and live inference
|-- Untitled1.ipynb            # Original notebook used during development
|-- age_detection_model.h5     # Trained age model
|-- requirements.txt
|-- README.md
```

> **Note:** The UTKFace dataset (~125 MB zip) is NOT included in this repo due to size.  
> Download it from: https://susanqq.github.io/UTKFace/  
> Extract it locally before training.  
> Download the pretrained model here: [age_detection_model.h5](https://github.com/KakashiShiren/facial-emotion-age-detection/releases/download/v1.0/age_detection_model.h5)

## Installation

Requirements:

- Python 3.8+
- A working webcam for live detection

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train the age model

Extract the UTKFace dataset and then run:

```bash
python facial_age.py train --dataset-path "C:\path\to\UTKFace"
```

If you place the dataset at `~/Downloads/archive/UTKFace`, the default path will work without extra arguments.

Optional flags:

- `--epochs 10`
- `--batch-size 32`
- `--model-output custom_model.h5`

### Run live age and emotion detection

Use the saved model:

```bash
python facial_age.py run --model-path age_detection_model.h5
```

If your webcam is not detected automatically, specify it explicitly:

```bash
python facial_age.py run --camera-index 1
```

Press `q` to close the webcam window.

## GitHub Pages

This repository now includes a static project site in `docs/` plus a GitHub Actions workflow at `.github/workflows/deploy-pages.yml`.

After you push to `main`, enable Pages in the repository settings:

1. Open GitHub repository settings.
2. Go to `Pages`.
3. Set the source to `GitHub Actions`.

Your project site will then publish at:

```text
https://kakashishiren.github.io/facial-emotion-age-detection/
```

Important: GitHub Pages can host the project website and documentation, but it cannot run the Python webcam app itself. The live age and emotion detection pipeline still runs locally with `python facial_age.py run`.

## Model Summary

### Age Estimation

- Input size: `128x128` RGB
- Four convolution blocks with batch normalization, max pooling, and dropout
- Dense head with 256 and 128 hidden units
- Output: one linear neuron for age regression
- Loss: mean absolute error

### Emotion Detection

- Library: [DeepFace](https://github.com/serengil/deepface)
- Face detection backend: OpenCV Haar cascade
- Output: dominant emotion per detected face

## Dataset Notes

- UTKFace is used for age-model training.
- FER-2013 is referenced in the paper, but is not required to run this repository.
- Large datasets and archives are intentionally excluded from source control.

## Known Limitations

- Age predictions are less reliable for very young and older faces.
- Accuracy drops with poor lighting, occlusion, or extreme head pose.
- Real-time performance depends on local CPU/GPU capability.

## Research Materials

The repository also includes the related project paper and presentation:

- `Research_Project_Paper.pdf`
- `Final_PPT.pptx`

## License

This project is intended for academic and educational use.
