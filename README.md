# Heart Disease Risk Predictor: Deployment

A Streamlit web app for the best model from `Applied_Machine_Learning_Project.ipynb`
(Logistic Regression, test accuracy 75.2%, ROC-AUC 0.831).

## Run it

```bash
cd deployment
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

If `model/heart_disease_lr.joblib` is missing, or you use a different scikit-learn version,
rebuild the model first with `python train_model.py`. It takes about 10 seconds.

## Files

| File | Purpose |
|---|---|
| `train_model.py` | Repeats the notebook pipeline (encoding, outlier capping, 80/20 split, scaling, ANOVA, Logistic Regression) and saves the model, scaler and test metrics. |
| `model/heart_disease_lr.joblib` | The saved model, scaler, feature order, metrics and 300 sample patients from the test set. |
| `app.py` | The Streamlit interface. It applies the notebook's preprocessing to the form input (one-hot flags, IQR outlier capping of ST depression, BMI, cholesterol and maximum heart rate, standard scaling) before predicting. |

## Verification

Every one of the 20,000 test patients was entered through the app's own prediction code
and compared with the notebook pipeline. All 20,000 labels matched, every probability agreed
to within 1e-15, and the app's accuracy is 75.16%, the same as the notebook.

## Using the app

1. Enter the 12 patient features, or click **Load a random test patient** to fill the form
   with a real patient the model never saw during training.
2. Click **Predict**. The app shows:
   - a **High risk** or **Low risk** result;
   - the **probability of heart disease**;
   - for a loaded test patient, their **actual diagnosis** and whether the model was right;
   - a chart of **which inputs pushed the prediction up or down** (coefficient × standardised value).
