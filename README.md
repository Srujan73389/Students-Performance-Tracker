# Student Performance Predictor

This repository contains the Machine Learning assignment project for the AID201A - Artificial Intelligence course (Ramaiah University of Applied Sciences, B.Tech, 6th Semester).

## Project Overview
The goal of this project is to predict student performance (Pass/Fail) based on demographic features, socioeconomic indicators, and academic preparedness. The project implements a complete machine learning pipeline including exploratory data analysis, feature engineering, model selection, hyperparameter tuning, and evaluation.

## File Structure
- `main.py`: The core machine learning pipeline. Generates the dataset, trains the models, and outputs all plots and artifacts.
- `report.md`: The 6-page maximum IEEE formatted project report.
- `requirements.txt`: Python dependencies required to run the project.

**The following files will be automatically generated when you run `main.py`:**
- `students.csv`: The generated synthetic dataset mimicking the Kaggle dataset.
- `eda_plots.png`: Dashboard showing feature distributions and relationships.
- `model_comparison.png`: Bar chart comparing CV ROC-AUC scores of different models.
- `feature_importance.png`: Bar chart showing the most important engineered features.
- `evaluation_plots.png`: Dashboard with Confusion Matrix, ROC curve, Precision-Recall Curve, and probability distributions.
- `student_artifacts.pkl`: The saved best model, scalers, and encoders.

## How to Run

1. **Install dependencies:**
   Make sure you have Python installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute the pipeline:**
   Run the main script to generate all outputs:
   ```bash
   python main.py
   ```
   *Note: If `students.csv` does not exist in the folder, the script will automatically generate 1000 realistic synthetic records before training the model.*
