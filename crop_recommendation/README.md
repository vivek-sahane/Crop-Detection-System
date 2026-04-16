# Crop Recommendation System

A machine learning-based system to recommend the best crop to grow based on soil and environmental conditions.

## Features

- Predicts optimal crop from 22 different crops
- Uses Random Forest classifier with 98.9% accuracy
- Web interface with Flask
- REST API for predictions
- Comprehensive EDA and model evaluation

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Generate dataset: `python data/generate_dataset.py`
4. Train model: `python model_training.py`
5. Run app: `python app.py`

Visit http://localhost:5000

## Dataset

The dataset contains 2200 samples with features:
- N (Nitrogen)
- P (Phosphorus)
- K (Potassium)
- temperature
- humidity
- ph
- rainfall
- label (crop type)

## Models

Trains and compares:
- Random Forest
- Decision Tree
- Gradient Boosting
- SVM
- KNN

Saves the best model (Random Forest) to models/ folder.