"""Train and run a facial age + emotion detection pipeline.

This module extracts the notebook logic into a reusable Python entry point so
the project can be run without Jupyter.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from deepface import DeepFace
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
)
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


IMAGE_SIZE = (128, 128)
DEFAULT_MODEL_PATH = Path("age_detection_model.h5")
DEFAULT_DATASET_PATH = Path.home() / "Downloads" / "archive" / "UTKFace"


def parse_utkface_filename(filename: str) -> tuple[int | None, int | None, int | None]:
    """Extract the age, gender, and ethnicity fields from a UTKFace filename."""
    try:
        base_name = filename.split(".")[0]
        parts = base_name.split("_")
        if len(parts) >= 3:
            return int(parts[0]), int(parts[1]), int(parts[2])
    except (ValueError, IndexError):
        pass
    return None, None, None


def load_utkface_dataset(dataset_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load UTKFace images and age labels into numpy arrays."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"UTKFace folder not found at {dataset_path}. "
            "Pass --dataset-path or extract the dataset there."
        )

    images: list[np.ndarray] = []
    ages: list[int] = []
    skipped_files = 0

    for image_path in dataset_path.iterdir():
        if image_path.suffix.lower() != ".jpg":
            continue

        age, _, _ = parse_utkface_filename(image_path.name)
        if age is None:
            skipped_files += 1
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            skipped_files += 1
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMAGE_SIZE)
        images.append(image.astype("float32") / 255.0)
        ages.append(age)

    if not images:
        raise RuntimeError(f"No valid images were loaded from {dataset_path}.")

    print(f"Loaded {len(images)} images from {dataset_path}")
    print(f"Skipped {skipped_files} files due to parse/load issues")

    return np.array(images), np.array(ages)


def create_age_model(input_shape: tuple[int, int, int] = (128, 128, 3)) -> Sequential:
    """Build the CNN used for age regression."""
    model = Sequential(
        [
            Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=input_shape),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.2),
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.3),
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.4),
            Conv2D(256, (3, 3), activation="relu", padding="same"),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.5),
            Flatten(),
            Dense(256, activation="relu"),
            BatchNormalization(),
            Dropout(0.5),
            Dense(128, activation="relu"),
            BatchNormalization(),
            Dropout(0.5),
            Dense(1, activation="linear"),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=0.001), loss="mae", metrics=["mae"])
    return model


def train_age_model(
    dataset_path: Path,
    model_output: Path,
    epochs: int = 5,
    batch_size: int = 32,
) -> None:
    """Train the age estimation model and save it to disk."""
    np.random.seed(42)
    images, ages = load_utkface_dataset(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        images, ages, test_size=0.2, random_state=42
    )

    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    train_generator = train_datagen.flow(x_train, y_train, batch_size=batch_size)

    age_model = create_age_model()
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5, min_lr=0.00001),
    ]

    steps_per_epoch = max(1, len(x_train) // batch_size)
    age_model.fit(
        train_generator,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
    )

    _, test_mae = age_model.evaluate(x_test, y_test, verbose=0)
    print(f"Test MAE: {test_mae:.2f} years")

    age_model.save(model_output)
    print(f"Saved model to {model_output}")


def _camera_indices(camera_index: int | None, max_index: int) -> Iterable[int]:
    if camera_index is not None:
        yield camera_index
        return
    for index in range(max_index + 1):
        yield index


def open_camera(camera_index: int | None = None, max_index: int = 4) -> cv2.VideoCapture:
    """Open the requested camera, or scan a small range for the first working one."""
    for index in _camera_indices(camera_index, max_index):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"Using camera index {index}")
            return cap
        cap.release()
    raise RuntimeError(
        "Could not open a webcam. Pass --camera-index explicitly if your device "
        "uses a non-default camera."
    )


def predict_emotion(face_roi: np.ndarray) -> str:
    """Run emotion classification on a face crop."""
    emotion_face = cv2.resize(face_roi, (224, 224))
    emotion_face_rgb = cv2.cvtColor(emotion_face, cv2.COLOR_BGR2RGB)
    result = DeepFace.analyze(
        emotion_face_rgb,
        actions=["emotion"],
        detector_backend="opencv",
        enforce_detection=False,
        silent=True,
    )
    if isinstance(result, list):
        return str(result[0]["dominant_emotion"])
    return str(result["dominant_emotion"])


def detect_age_and_emotion_live(
    model_path: Path = DEFAULT_MODEL_PATH,
    camera_index: int | None = None,
) -> None:
    """Run real-time age and emotion detection using the webcam."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train the model first or pass --model-path."
        )

    age_model = load_model(model_path)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    cap = open_camera(camera_index=camera_index)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read from webcam. Stopping.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                face_roi = frame[y : y + h, x : x + w]

                try:
                    face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, IMAGE_SIZE)
                    face_input = np.expand_dims(face_resized.astype("float32") / 255.0, axis=0)
                    predicted_age = int(age_model.predict(face_input, verbose=0)[0][0])
                    emotion = predict_emotion(face_roi)
                except Exception as exc:
                    print(f"Detection error: {exc}")
                    predicted_age = -1
                    emotion = "Unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                age_text = "Age: ?" if predicted_age < 0 else f"Age: {predicted_age}"
                cv2.putText(
                    frame,
                    age_text,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (36, 255, 12),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Emotion: {emotion}",
                    (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (36, 255, 12),
                    2,
                )

            cv2.imshow("Age and Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the age estimation model.")
    train_parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path(os.environ.get("UTKFACE_PATH", DEFAULT_DATASET_PATH)),
        help="Path to the extracted UTKFace image folder.",
    )
    train_parser.add_argument(
        "--model-output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained Keras model.",
    )
    train_parser.add_argument("--epochs", type=int, default=5, help="Training epochs.")
    train_parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")

    run_parser = subparsers.add_parser("run", help="Run live age + emotion detection.")
    run_parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to a trained Keras model.",
    )
    run_parser.add_argument(
        "--camera-index",
        type=int,
        default=None,
        help="Camera index to use. If omitted, the script scans indices 0-4.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        train_age_model(
            dataset_path=args.dataset_path,
            model_output=args.model_output,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
    elif args.command == "run":
        detect_age_and_emotion_live(
            model_path=args.model_path,
            camera_index=args.camera_index,
        )


if __name__ == "__main__":
    main()
