import streamlit as st

PROJECTS = [
    {
        "page": "house-price-prediction/streamlit.py", "title": "House Price Prediction",
        "icon": ":material/home_work:", "color": "blue", "task": "Regression", "model": "Random Forest",
        "description": "Estimates a property's sale price from its size, age, rooms, and running costs.",
        "metric": "Typical error (MAE)", "value": "$48k",
    },
    {
        "page": "loan-eligibility-prediction/streamlit.py", "title": "Loan Eligibility Prediction",
        "icon": ":material/account_balance:", "color": "green", "task": "Classification", "model": "Random Forest",
        "description": "Estimates whether a loan application is likely to be approved, based on past decisions.",
        "metric": "Cross-validated accuracy", "value": "77.5%",
    },
    {
        "page": "customer-segmentation/streamlit.py", "title": "Mall Customer Segmentation",
        "icon": ":material/groups:", "color": "orange", "task": "Clustering", "model": "K-Means",
        "description": "Places a shopper in the closest customer segment using age, income, and spending.",
        "metric": "Customer segments", "value": "5",
    },
    {
        "page": "graduate-admission-prediction/streamlit.py", "title": "Applicant Profile Strength",
        "icon": ":material/school:", "color": "violet", "task": "Classification", "model": "Neural Network",
        "description": "Checks how strong a graduate applicant's profile is from scores and experience.",
        "metric": "Cross-validated accuracy", "value": "92%",
    },
]

st.title("Machine Learning Portfolio")
st.markdown(
    "#### Four models, taken from notebook to working app\n"
    "Each project is a modular Python pipeline with logging and error handling. "
    "Pick one, enter some values, and see what the model predicts."
)

st.write("")
for column, (label, value) in zip(st.columns(3), [
    ("Live projects", "4"),
    ("Types of machine learning task", "3"),
    ("Built with", "scikit-learn"),
]):
    column.metric(label, value, border=True)

st.divider()
st.subheader("Projects")

# Two cards per row
for start in range(0, len(PROJECTS), 2):
    for column, project in zip(st.columns(2), PROJECTS[start:start + 2]):
        with column.container(border=True, height="stretch"):
            st.markdown(f"### {project['icon']} {project['title']}")
            st.markdown(
                f":{project['color']}-badge[{project['task']}] :gray-badge[{project['model']}]"
            )
            st.write(project["description"])
            st.metric(project["metric"], project["value"])
            st.page_link(project["page"], label="**Try it**", icon=":material/arrow_forward:")

st.divider()
st.caption(
    "Built with Python, pandas, scikit-learn, and Streamlit. "
    "These are learning projects on course datasets, not tools for real financial or admission decisions."
)
