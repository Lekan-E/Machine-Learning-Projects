import pandas as pd
from sklearn.model_selection import train_test_split

# Shared with train_model.py so both use exactly the same train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

def load_and_preprocess_data(file_path):

    # import data from final.csv
    df = pd.read_csv(file_path)
    
    # impute missing values using the training rows only, so the test set has no influence
    train_rows, _ = train_test_split(df, test_size=TEST_SIZE, stratify=df['Loan_Approved'],
                                     random_state=RANDOM_STATE)

    for col in ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
                'Loan_Amount_Term', 'Credit_History', 'Property_Area']:
        df[col] = df[col].fillna(train_rows[col].mode()[0])

    for col in ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount']:
        df[col] = df[col].fillna(train_rows[col].median())

    df['Loan_Approved'] = df['Loan_Approved'].map({'Y': 1, 'N': 0})

    # drop the 'Loan_ID' variables
    df = df.drop('Loan_ID', axis=1)

    return df