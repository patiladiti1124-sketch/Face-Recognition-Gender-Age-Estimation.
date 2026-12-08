"""Detect a face and run age/gender-model predictions."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from tensorflow import keras

IMAGE_SIZE = (64, 64)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="artifacts/age_gender_model.keras")
    args = parser.parse_args()

    image_path, model_path = Path(args.image), Path(args.model)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not model_path.is_file():
        raise FileNotFoundError("Model not found. Train it first; see README.md.")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(40, 40))
    if len(faces) == 0:
        print("No frontal face detected. Try a clear, front-facing image.")
        return

    model = keras.models.load_model(model_path)
    for number, (x, y, width, height) in enumerate(faces, start=1):
        face = image[y:y + height, x:x + width]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, IMAGE_SIZE).astype(np.float32) / 255.0
        prediction = model.predict(np.expand_dims(face, axis=0), verbose=0)
        age = float(np.asarray(prediction["age"]).reshape(-1)[0])
        score = float(np.asarray(prediction["gender"]).reshape(-1)[0])
        class_label = 1 if score >= 0.5 else 0
        print(f"Face {number}: estimated age {age:.1f}; "
              f"dataset gender class {class_label} (score {score:.3f})")

if __name__ == "__main__":
    main()
