# Final-project-ML

# ChurnScope: Customer Churn Prediction

Team 36, "The Retention Analysts". Final project for the Machine Learning course.

**Live app:** [https://team36-churn.streamlit.app](https://finalml-team36.streamlit.app/)

## What it does
The app predicts whether a telecom customer is likely to churn (leave the company).
Enter a customer's details, or press **Random customer** to load a real one, then click **Predict**
to see the churn probability and the 5 most similar customers the model used.

## Data
Iranian Customer Churn dataset (UCI Machine Learning Repository).
3,150 customers, 2,850 after removing 300 duplicates. 13 features plus the target `Churn`:
Call Failure, Complains, Subscription Length, Charge Amount, Seconds of Use, Frequency of use,
Frequency of SMS, Distinct Called Numbers, Age Group, Tariff Plan, Status, Age, Customer Value.

Preprocessing:
- new feature `Sec per Call` = Seconds of Use / Frequency of use
- Tariff Plan and Status recoded from 1/2 to 0/1
- StandardScaler on the 9 numeric features

## Model
K-Nearest Neighbors (k = 5) in a scikit-learn Pipeline, 80/20 stratified split.

| Metric | Value |
|---|---|
| Test accuracy | 0.942 |
| Test F1 (churn) | 0.816 |
| Cross-validation F1 | 0.842 |

**Strength:** catches customers who complain, a strong churn signal.
**Limitation:** misses "quiet" churners, and with k = 5 the probability is always 0, 20, 40, 60, 80 or 100%.

## App pages
- **Predict**: enter a customer and get a prediction
- **About the model**: metrics, confusion matrix and how KNN works
- **Data insights**: charts from the dataset

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Files
- `app.py`: Streamlit app
- `model.joblib`: trained model
- `train_model.py`: training script
- `Customer Churn.csv`: dataset
- `requirements.txt`: dependencies (Python 3.13)
