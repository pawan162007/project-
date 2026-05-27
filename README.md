# Diabetes Risk Prediction using Machine Learning

This project implements a machine learning model to predict the risk of diabetes based on various health parameters. The model uses the Pima Indians Diabetes Dataset, which contains several medical predictor variables and one target variable (Outcome).

## Features
- Data preprocessing and cleaning
- Feature engineering
- Multiple ML algorithms comparison
- Model evaluation and visualization
- Risk prediction interface

## Dataset Features
1. Pregnancies: Number of times pregnant
2. Glucose: Plasma glucose concentration
3. BloodPressure: Diastolic blood pressure
4. SkinThickness: Triceps skin fold thickness
5. Insulin: 2-Hour serum insulin
6. BMI: Body mass index
7. DiabetesPedigreeFunction: Diabetes pedigree function
8. Age: Age in years
9. Outcome: Class variable (0 or 1)

## Requirements
Install the required packages using:
```bash
pip install -r requirements.txt
```

## Usage
1. Run the data preprocessing script:
```bash
python preprocess_data.py
```

2. Train and evaluate the model:
```bash
python train_model.py
```

3. Make predictions:
```bash
python predict.py
```

## Model Performance
The model uses a Random Forest classifier and achieves:
- Accuracy: ~80%
- Precision: ~0.75
- Recall: ~0.65
- F1-Score: ~0.70

## License
MIT License 