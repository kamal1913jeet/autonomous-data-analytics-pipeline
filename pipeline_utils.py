import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import io

def load_data(uploaded_file):
    """Loads CSV or Excel files into a Pandas DataFrame."""
    try:
        if uploaded_file.name.endswith('.csv'):
            return pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            return pd.read_excel(uploaded_file)
        else:
            return None
    except Exception as e:
        raise ValueError(f"Error loading file: {e}")

def get_eda_summary(df):
    """Generates comprehensive Exploratory Data Analysis metrics."""
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()

    missing_df = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes.values,
        'Missing Values': df.isnull().sum().values,
        'Missing (%)': np.round((df.isnull().sum().values / len(df)) * 100, 2),
        'Unique Values': df.nunique().values
    })

    return {
        "shape": df.shape,
        "duplicates": df.duplicated().sum(),
        "info": info_str,
        "missing_summary": missing_df,
        "numeric_desc": df.describe().T if not df.select_dtypes(include=np.number).empty else pd.DataFrame(),
        "categorical_desc": df.describe(include=['object', 'category']).T if not df.select_dtypes(include=['object', 'category']).empty else pd.DataFrame()
    }

def clean_data(df, remove_duplicates=True, num_strategy="Mean", cat_strategy="Mode", drop_thresh=100):
    """Cleans the dataset based on user-selected strategies."""
    df_clean = df.copy()

    # 1. Drop columns exceeding missing value threshold
    if drop_thresh < 100:
        limit = len(df_clean) * (drop_thresh / 100.0)
        df_clean = df_clean.dropna(thresh=len(df_clean) - limit, axis=1)

    # 2. Remove duplicate rows
    if remove_duplicates:
        df_clean = df_clean.drop_duplicates()

    # 3. Handle Missing Values
    num_cols = df_clean.select_dtypes(include=np.number).columns
    cat_cols = df_clean.select_dtypes(exclude=np.number).columns

    if num_strategy == "Drop Rows":
        df_clean = df_clean.dropna(subset=num_cols)
    else:
        for col in num_cols:
            if df_clean[col].isnull().sum() > 0:
                if num_strategy == "Mean":
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                elif num_strategy == "Median":
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                elif num_strategy == "Zero":
                    df_clean[col].fillna(0, inplace=True)

    if cat_strategy == "Drop Rows":
        df_clean = df_clean.dropna(subset=cat_cols)
    else:
        for col in cat_cols:
            if df_clean[col].isnull().sum() > 0:
                if cat_strategy == "Mode" and not df_clean[col].mode().empty:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
                else:
                    df_clean[col].fillna("Unknown", inplace=True)

    return df_clean

def preprocess_data(df, type_conversions, encode_cols, encoding_method, scale_cols, scaling_method):
    """Handles type casting, categorical encoding, and numerical scaling."""
    df_proc = df.copy()

    # 1. Data Type Conversions
    for col, target_type in type_conversions.items():
        try:
            if target_type == "Numeric (float)":
                df_proc[col] = pd.to_numeric(df_proc[col], errors='coerce')
            elif target_type == "Integer (int)":
                df_proc[col] = pd.to_numeric(df_proc[col], errors='coerce').fillna(0).astype(int)
            elif target_type == "String / Categorical":
                df_proc[col] = df_proc[col].astype(str)
            elif target_type == "Datetime":
                df_proc[col] = pd.to_datetime(df_proc[col], errors='coerce')
        except Exception as e:
            raise ValueError(f"Failed converting '{col}' to {target_type}: {e}")

    # 2. Categorical Encoding
    if encode_cols:
        if encoding_method == "Label Encoding":
            le = LabelEncoder()
            for col in encode_cols:
                df_proc[col] = le.fit_transform(df_proc[col].astype(str))
        elif encoding_method == "One-Hot Encoding":
            df_proc = pd.get_dummies(df_proc, columns=encode_cols, drop_first=True, dtype=int)

    # 3. Numerical Scaling
    if scale_cols and scaling_method != "None":
        scaler = StandardScaler() if scaling_method == "Standard Scaler (Z-score)" else MinMaxScaler()
        df_proc[scale_cols] = scaler.fit_transform(df_proc[scale_cols])

    return df_proc

def apply_custom_transformation(df, new_col_name, expression):
    """Safely evaluates arithmetic/pandas expressions to create new features."""
    df_trans = df.copy()
    if not new_col_name or not expression:
        raise ValueError("Both new column name and formula expression are required.")
    
    # df.eval allows column-wise math operations safely (e.g., ColA + ColB * 2)
    df_trans[new_col_name] = df_trans.eval(expression)
    return df_trans