# Face Recognition: Gender Prediction and Age Estimation

A portfolio-ready academic starter project demonstrating a multi-output deep-learning model for facial age estimation and dataset gender-class classification using TensorFlow/Keras and OpenCV.

**Please note:** This is a reproducible starter implementation based on the project topic in your resume. It is not a copy of your original university project and does not claim to reproduce any previously reported accuracy. Training results depend on the dataset, preprocessing, model settings, and evaluation split.

## Project overview
The model produces two outputs from a face image:
- Age: a numerical estimate in years (regression).
- Gender class: one of the two labels used by the dataset (classification).

This example expects the UTKFace filename convention: `[age]_[gender]_[race]_[date&time].jpg`. Check the dataset documentation and labels before use. A two-class dataset label is a technical limitation and should not be interpreted as a person's gender identity.

## Repository structure
```text
face_recognition_gender_age_estimation/
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── prepare_data.py
    ├── model.py
    ├── train.py
    └── predict.py
```

## 1. Setup
Python 3.10 or 3.11 is recommended.
```bash
python -m venv .venv
```
Activate:
- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install:
```bash
pip install -r requirements.txt
```

## 2. Dataset
Obtain the UTKFace dataset from its official project/source page or an authorized academic dataset repository. Review its license and terms. Extract images into `data/UTKFace/`.

Example filename: `25_0_2_201701....jpg`

Do not upload the dataset to GitHub unless its license explicitly permits redistribution. Keep it local.

## 3. Train
From the repository root:
```bash
python src/train.py --data_dir data/UTKFace --epochs 10 --batch_size 32
```
The script creates a validation split and saves the model to `artifacts/age_gender_model.keras`. It reports age mean absolute error (MAE) and gender-class accuracy on the held-out validation split. These are measured results, not guaranteed performance figures.

## 4. Predict
After training:
```bash
python src/predict.py --image path/to/face.jpg --model artifacts/age_gender_model.keras
```
OpenCV's frontal-face detector locates a face crop before inference. If no face is detected, the script prints a message and exits.

## 5. Model workflow
1. Load images and parse age/gender labels from filenames.
2. Resize images to 64 × 64 pixels and normalize pixel values to 0–1.
3. Train a shared CNN feature extractor.
4. Use two output heads: age regression (linear) and gender-class prediction (sigmoid).
5. Evaluate age with MAE and gender class with accuracy.

## 6. Limitations and responsible use
- This is an educational demonstration, not a system for consequential decisions.
- Age estimates can be inaccurate due to lighting, pose, image quality, occlusion, and dataset bias.
- The two-class gender label is a limitation of the dataset and does not represent the full diversity of gender identities.
- Do not use this project to identify people or make employment, education, credit, or health decisions.
- Use only images and datasets you are authorized to process.

## Technologies
Python · TensorFlow/Keras · OpenCV · NumPy · scikit-learn

## Future improvements
- Compare CNN architectures and image sizes.
- Add data augmentation and regularization.
- Document experimental settings and training curves.
- Perform careful error analysis and evaluate dataset limitations.
