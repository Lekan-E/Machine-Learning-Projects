import os
import pandas as pd
import pickle
import streamlit as st
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from logger import get_logger
logger = get_logger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load pretrained model and the scaler used fr training
try:
    with open(os.path.join(BASE_DIR, 'models', 'RFmodel.pkl'), 'rb') as file:
        rf_model = pickle.load(file)

    with open(os.path.join(BASE_DIR, 'models', 'scaler.pkl'), 'rb') as file:
        scaler = pickle.load(file)

    logger.info("Model and scaler loaded successfully.")
except Exception:
    logger.exception("Failed to load model or scaler.")
    st.error("The prediction model could not be loaded.")
    st.stop()

st.title("Credit Loan Eligibility Predictor")
st.write("""
This app estimates whether a loan application is likely to be approved,
based on past data and various personal and financial characteristics.
""")

# Prepare the form to collect user inputs
with st.form("user_inputs"):
    st.subheader("Loan Applicant Details")

    # Gender input
    Gender = st.selectbox("Gender", options=["Male", "Female"])

    # Marital Status
    Married = st.selectbox("Marital Status", options=["Yes", "No"])

    # Dependents
    Dependents = st.selectbox("Number of Dependents",
                               options=["0", "1", "2", "3+"])

    # Education
    Education = st.selectbox("Education Level",
                              options=["Graduate", "Not Graduate"])

    # Self Employment
    Self_Employed = st.selectbox("Self Employed", options=["Yes", "No"])

    # Applicant Income
    ApplicantIncome = st.number_input("Applicant Monthly Income",
                                       min_value=0,
                                       step=1000)

    # Coapplicant Income
    CoapplicantIncome = st.number_input("Coapplicant Monthly Income",
                                         min_value=0,
                                         step=1000)

    # Loan Amount
    LoanAmount = st.number_input("Loan Amount ($ thousands)",
                                  min_value=9,
                                  max_value=700,
                                  value=128,
                                  step=1,
                                  help="Enter 128 for a $128,000 loan")

    # Loan Amount Term
    Loan_Amount_Term = st.selectbox("Loan Amount Term (Months)",
                                    options=["12", "36", "60", "84", "120", "180", "240", "300", "360", "480"],
                                    index=8)

    # Credit History
    Credit_History = st.selectbox("Do you have a credit history?",
                                  options=["Yes", "No"])

    # Property Area
    Property_Area = st.selectbox("Property Area",
                                 options=["Urban", "Semiurban", "Rural"])

    # Submit button
    submitted = st.form_submit_button("Estimate Approval")

# Handle the dummy variables to pass to the model
if submitted:
    logger.info(
        "User query received: Gender=%s, Married=%s, Dependents=%s, Education=%s, "
        "Self_Employed=%s, ApplicantIncome=%s, CoapplicantIncome=%s, LoanAmount=%s, "
        "Loan_Amount_Term=%s, Credit_History=%s, Property_Area=%s",
        Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome,
        CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area,
    )

    try:
        # Build one row with the same column names used in training
        applicant = pd.DataFrame([{
            'ApplicantIncome': ApplicantIncome, 'CoapplicantIncome': CoapplicantIncome,
            'LoanAmount': LoanAmount, 'Loan_Amount_Term': int(Loan_Amount_Term),
            'Credit_History': 1 if Credit_History == "Yes" else 0,
            'Gender': Gender, 'Married': Married, 'Dependents': Dependents,
            'Education': Education, 'Self_Employed': Self_Employed, 'Property_Area': Property_Area,
        }])

        # One-hot encode, then match the training columns and their order.
        # Categories the applicant didn't pick are filled with 0
        prediction_input = pd.get_dummies(
            applicant,
            columns=['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area'],
            dtype=int
        ).reindex(columns=scaler.feature_names_in_, fill_value=0)

        # Scale the input the same way the training data was scaled
        prediction_input_scaled = scaler.transform(prediction_input)

        # Make prediction
        new_prediction = rf_model.predict(prediction_input_scaled)
        approval_probability = rf_model.predict_proba(prediction_input_scaled)[0][1]
        logger.info("Prediction result: %s (approval probability: %.4f)", new_prediction[0], approval_probability)

        # Display result
        st.subheader("Prediction Result:")
        if new_prediction[0] == 1:
            st.success("Likely to be approved, based on past data. 🎉")
        else:
            st.error("Likely to be declined, based on past data. This is not a lending decision.")
        st.metric("Estimated Approval Probability", f"{approval_probability:.0%}")

        # Echo back the submitted details so the user can confirm what was predicted on
        st.subheader("Submitted Applicant Details:")
        submitted_details = pd.DataFrame({
            "Field": [
                "Gender", "Marital Status", "Dependents", "Education Level",
                "Self Employed", "Applicant Monthly Income", "Coapplicant Monthly Income",
                "Loan Amount ($ thousands)", "Loan Amount Term (Months)", "Has Credit History", "Property Area",
            ],
            "Value": [
                Gender, Married, Dependents, Education, Self_Employed,
                f"{ApplicantIncome:,}", f"{CoapplicantIncome:,}", f"{LoanAmount:,}",
                Loan_Amount_Term, Credit_History, Property_Area,
            ],
        })
        st.table(submitted_details.set_index("Field"))
    except Exception:
        logger.exception("Prediction failed for the submitted query.")
        st.error("Something went wrong while making the prediction. Please check your inputs and try again.")

st.write(
    """We used a machine learning (Random Forest) model for this estimate. The chart below shows the
    model's overall feature importance (learned from the training data)."""
)
st.image(os.path.join(BASE_DIR, "feature_importance.png"))
