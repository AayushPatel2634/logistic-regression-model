# Titanic Survival Prediction

A simple machine learning project that predicts passenger survival on the Titanic using logistic regression.

## Files

- `survival.py` - Python script that loads the Titanic dataset, preprocesses the data, trains a logistic regression model, and evaluates accuracy.
- `titanic.csv` - Titanic passenger dataset.

## Requirements

- Python 3.11+ (Python 3.13 is used in this workspace)
- pandas
- numpy
- scikit-learn

## Setup

1. Create a virtual environment (optional but recommended):

```bash
python -m venv venv
```

2. Activate the environment:

- Windows:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- macOS/Linux:
  ```bash
  source venv/bin/activate
  ```

3. Install required packages:

```bash
pip install pandas numpy scikit-learn
```

## Usage

Run the script from the project folder:

```bash
python survival.py
```

The script prints dataset info and the logistic regression model accuracy.

## Notes

- The script preprocesses the data by filling missing values and encoding categorical fields.
- Only numeric features are used for training.
- This is a starting point for Titanic survival prediction and can be improved with feature engineering and model tuning.
