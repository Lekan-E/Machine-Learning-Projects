"""One app for all four projects. Run with: streamlit run Home.py"""
import os
import sys

import streamlit as st

# Stop with a clear message, not a traceback, if the wrong environment is running the app
if tuple(int(part) for part in st.__version__.split(".")[:2]) < (1, 69):
    st.error(
        f"This app needs Streamlit 1.69 or newer, but version {st.__version__} is running. "
        "In the ml-deployment-case-study folder, run `source .venv/bin/activate`, "
        "then `python -m streamlit run Home.py`."
    )
    st.stop()

# The segmentation app imports from its own src folder
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT, "customer-segmentation"))

pages = {
    "": [st.Page("overview.py", title="Home", icon=":material/dashboard:", default=True)],
    "Projects": [
        st.Page("house-price-prediction/streamlit.py", title="House Price",
                icon=":material/home_work:", url_path="house-price"),
        st.Page("loan-eligibility-prediction/streamlit.py", title="Loan Eligibility",
                icon=":material/account_balance:", url_path="loan"),
        st.Page("customer-segmentation/streamlit.py", title="Customer Segments",
                icon=":material/groups:", url_path="segments"),
        st.Page("graduate-admission-prediction/streamlit.py", title="Applicant Profile",
                icon=":material/school:", url_path="admission"),
    ],
}

page = st.navigation(pages)

# Must come before anything is drawn. Only the home page uses the wide layout
st.set_page_config(layout="wide" if page.title == "Home" else "centered")

# Profile pinned to the bottom of the sidebar, shown on every page
with st.sidebar.container(key="profile"):
    st.markdown("**Olamilekan Elegbede**")
    st.caption("Data Scientist · Data Analyst · AI Operations")
    st.markdown(
        ":material/language: [Portfolio](https://lekan-e.github.io/portfolio/)  \n"
        ":material/work: [LinkedIn](https://www.linkedin.com/in/lekanelegbede/)  \n"
        ":material/code: [GitHub](https://github.com/Lekan-E)"
    )

st.html("<style>.st-key-profile { position: fixed; bottom: 1.5rem; width: auto; }</style>")

page.run()
