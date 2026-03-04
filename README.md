# AI-Based Sleep Apnea Detection System

This project detects breathing abnormalities using:
- Nasal airflow
- Thoracic movement
- SpO2 signals

Models:
- 1D CNN
- Conv-LSTM (optional)

Validation:
- Leave-One-Subject-Out

Run Instructions:
python scripts/create_dataset.py -in_dir Data -out_dir Dataset
python scripts/train_model.py
