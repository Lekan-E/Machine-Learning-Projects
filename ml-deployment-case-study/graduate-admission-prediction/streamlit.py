import os
import pandas as pd
import pickle
import streamlit as st
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

from logger import get_logger
logger = get_logger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the trained model and the scaler used to prepare its input
try:
    with open(os.path.join(BASE_DIR, 'models', 'MLPmodel.pkl'), 'rb') as file:
        mlp_model = pickle.load(file)

    with open(os.path.join(BASE_DIR, 'models', 'scaler.pkl'), 'rb') as file:
        scaler = pickle.load(file)

    logger.info("Model and scaler loaded successfully.")
except Exception:
    logger.exception("Failed to load model or scaler.")
    st.error("The prediction model could not be loaded. Please contact the app administrator.")
    st.stop()

st.title("UCLA Applicant Profile Strength")
st.write("""
This app estimates whether an academic profile is strong for UCLA's Master's program, meaning
an admission chance of 80% or higher in the training data, using a neural network
(MLPClassifier). It does not predict an actual admission decision.
""")

with st.form("user_inputs"):
    st.subheader("Applicant Profile")
    st.caption("GRE and TOEFL results are both required. Limits reflect the data the model learned from.")

    GRE_Score = st.number_input("GRE Score (290-340)", min_value=290, max_value=340, value=310, step=1)
    TOEFL_Score = st.number_input("TOEFL Score (92-120)", min_value=92, max_value=120, value=100, step=1)
    University_Rating = st.selectbox("Bachelor's University Rating (out of 5)", options=["1", "2", "3", "4", "5"])
    SOP = st.slider("Statement of Purpose Strength (out of 5)", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
    LOR = st.slider("Letter of Recommendation Strength (out of 5)", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
    CGPA = st.number_input("Undergraduate CGPA (6.8-10)", min_value=6.8, max_value=10.0, value=8.0, step=0.1)
    Research = st.selectbox("Research Experience", options=["Yes", "No"])

    submitted = st.form_submit_button("Check Profile Strength")

if submitted:
    logger.info(
        "User query received: GRE_Score=%s, TOEFL_Score=%s, University_Rating=%s, SOP=%s, "
        "LOR=%s, CGPA=%s, Research=%s",
        GRE_Score, TOEFL_Score, University_Rating, SOP, LOR, CGPA, Research,
    )

    try:
        # Build one row with the same column names used in training
        applicant = pd.DataFrame([{
            'GRE_Score': GRE_Score, 'TOEFL_Score': TOEFL_Score, 'SOP': SOP, 'LOR': LOR, 'CGPA': CGPA,
            'University_Rating': University_Rating,
            'Research': 1 if Research == "Yes" else 0,
        }])

        # One-hot encode, then match the training columns and their order.
        # Categories the applicant didn't pick are filled with 0
        prediction_input = pd.get_dummies(
            applicant, columns=['University_Rating', 'Research'], dtype=int
        ).reindex(columns=scaler.feature_names_in_, fill_value=0)

        # Scale the input the same way the training data was scaled
        prediction_input_scaled = scaler.transform(prediction_input)

        # Make prediction
        new_prediction = mlp_model.predict(prediction_input_scaled)
        admit_probability = mlp_model.predict_proba(prediction_input_scaled)[0][1]
        logger.info("Prediction result: %s (admit probability: %.4f)", new_prediction[0], admit_probability)

        # Display result
        st.subheader("Prediction Result:")
        if new_prediction[0] == 1:
            st.success("Your profile looks strong. 🎉")
        else:
            st.info("Your profile is below the strong-profile level. This does not mean you would be rejected.")
        st.metric("Probability of a strong profile (admit chance ≥ 80%)", f"{admit_probability:.0%}")

        # Echo back the submitted details so the user can confirm what was predicted on
        st.subheader("Submitted Applicant Profile:")
        submitted_details = pd.DataFrame({
            "Field": [
                "GRE Score", "TOEFL Score", "Bachelor's University Rating",
                "Statement of Purpose Strength", "Letter of Recommendation Strength",
                "Undergraduate CGPA", "Research Experience",
            ],
            "Value": [
                str(GRE_Score), str(TOEFL_Score), University_Rating,
                str(SOP), str(LOR), str(CGPA), Research,
            ],
        })
        st.table(submitted_details.set_index("Field"))
    except Exception:
        logger.exception("Prediction failed for the submitted query.")
        st.error("Something went wrong while making the prediction. Please check your inputs and try again.")
