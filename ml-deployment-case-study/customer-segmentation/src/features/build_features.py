# Columns the clustering model is trained on. main.py and streamlit.py import this list
FEATURE_COLS = ['Age', 'Annual_Income', 'Spending_Score']

def select_features(df, feature_cols=FEATURE_COLS):
    """
    Select the features the clustering model is trained on.

    Args:
        df (pandas.DataFrame): The preprocessed customer data.
        feature_cols (list): Columns to use for clustering.
    """
    X = df[feature_cols]

    return X
