# Machine Learning Deployment Case Study

Four machine learning notebooks from coursework, rebuilt as modular Python pipelines with
logging and error handling, and served together in one Streamlit app.

## Streamlit App
Link  - https://ml-coursework-ola.streamlit.app/

## Projects

| Project | Task | Model | Result |
|---|---|---|---|
| [House Price Prediction](house-price-prediction/) | Regression | Random Forest | About $48k mean absolute error |
| [Loan Eligibility Prediction](loan-eligibility-prediction/) | Classification | Random Forest | 77.5% cross-validated accuracy |
| [Mall Customer Segmentation](customer-segmentation/) | Clustering | K-Means | 5 segments (silhouette score 0.41) |
| [Applicant Profile Strength](graduate-admission-prediction/) | Classification | Neural network | 92% cross-validated accuracy |

## Project structure

```
ml-deployment-case-study/
├── house-price-prediction/
├── loan-eligibility-prediction/
├── customer-segmentation/
├── graduate-admission-prediction/
├── Home.py             # combined app: navigation and sidebar
├── overview.py         # landing page with a card for each project
├── logger.py           # logging configuration for the combined app
└── requirements.txt    # packages for the combined app
```

Each project folder follows the same layout:

```
project/
├── data/               # raw and processed datasets
├── models/             # trained model and scaler
├── src/                # data loading, features, training, evaluation
├── main.py             # training pipeline
└── streamlit.py        # prediction app
```

## Run the app

The app needs Streamlit 1.69 or newer. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run Home.py
```

## Things to know

- **House price:** property tax and insurance are inputs. Both usually depend on a home's value,
  so the error is likely to be higher when they are unknown.
- **Loan eligibility:** logistic regression scored higher (80.6%) than the Random Forest, and both
  miss more than half of rejected applications.
- **Admission:** the model predicts whether the dataset's admission chance is 80% or higher, not an
  actual admission decision.
- These are learning projects on course datasets, not tools for real financial or admission
  decisions.

## Report

[Modularizing and Deploying Machine Learning](Olamilekan_Elegbede_FinalReport.pdf) documents the
original refactoring. Some models and results have changed since it was written.

## Logging & error handling

- Model loads and predictions are logged to `logs/app.log`.
- If a model fails to load or a prediction fails, the app shows a short message and logs the error.

## Author

Olamilekan Elegbede: [Portfolio](https://lekan-e.github.io/portfolio/) ·
[LinkedIn](https://www.linkedin.com/in/lekanelegbede/) · [GitHub](https://github.com/Lekan-E)
