# Diabetes Prediction with TensorFlow

This project uses a fully TensorFlow-based neural network to predict the likelihood of diabetes based on medical data.

## Files
- `main.py`: Main script to load data, train model, evaluate, and plot
- `diabetes_model.h5`: Saved trained model
- `data/diabetes.csv`: Dataset used

## Model Structure
- 2 hidden layers (32 + 16 ReLU units)
- 1 output layer (Sigmoid for binary classification)

## How to Run
1. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

2. Run the project:
    ```
    python main.py
    ```

## Results
- Achieves ~80-85% test accuracy.
- Training history is visualized after training.

## Dataset
- [Kaggle Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)