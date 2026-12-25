# Predicting Chances of Admission at UCLA

Neural network (MLPClassifier) that predicts whether a student is likely to be admitted to UCLA's Master's program. (92% cross-validated accuracy)


## Streamlit App
Link  - https://lekan-e-bisi-proj-ml2l212admission-chances-uclastreamlit-rnefyb.streamlit.app/


## Project structure

```
admission_chances_ucla/
├── data/
│   ├── raw/                     # original Admission.csv
│   └── processed/               # dummy-encoded dataset used for training
├── models/
│   ├── MLPmodel.pkl             # trained neural network
│   └── scaler.pkl               # MinMaxScaler fit on the training split only
├── src/
│   ├── data/make_dataset.py         # load, binarize the target, clean the raw data
│   ├── features/build_features.py   # one-hot encode categorical columns
│   ├── models/train_model.py        # train/test split, scaling, model training
│   └── models/predict_model.py      # accuracy + confusion matrix
├── main.py                      # training pipeline entry point
└── streamlit.py                 # interactive prediction app
```


## Model

The target `Admit_Chance` (0-1) is binarized at a 0.8 threshold, per the notebook, then
predicted as a classification task with an `MLPClassifier`.

This pipeline trains `hidden_layer_sizes=(32,)` with `max_iter=1000`.

## Results

| Model (5-fold cross-validation) | Average accuracy | Std. dev. |
|---|---|---|
| Neural network | 92.2% | ±2.9 |
| Logistic regression | 90.8% | ±1.7 |
| Always predicting "no" | 69.0% | n/a |

Cross-validation used stratified, shuffled folds (`random_state=42`), with the scaler fitted on each training fold only.

The single train/test split in `main.py` gives 91% accuracy. The network size was chosen using that test set, and these cross-validation folds reuse the same data, so both figures may be somewhat optimistic. The network's lead over logistic regression is small compared with the variation between folds.

Categorical columns (`University_Rating`, `Research`) are one-hot encoded, and all features are scaled with `MinMaxScaler` fit only on the training split before being saved alongside the model.

The Streamlit app collects an applicant's profile, predicts admit/no-admit along with an estimated admission probability, and returns back the submitted profile for confirmation.

## Logging & error handling

- Model/scaler loads and predictions are logged to `logs/app.log` via `logger.py`.
- If the model or scaler fails to load, the app shows a friendly error and stops rather than crashing.
- If a prediction fails for a given input, the error is logged and a friendly message is shown without taking down the app.

