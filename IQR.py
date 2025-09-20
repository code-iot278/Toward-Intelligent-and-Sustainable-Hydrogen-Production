import pandas as pd

# -------------------------------
# 1. Load the dataset
# -------------------------------
input_file = "/content/hydrogen_production_imputed_MissForest.csv"  # use your imputed CSV
df = pd.read_csv(input_file)

# -------------------------------
# 2. Identify numerical columns
# -------------------------------
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
num_cols = [col for col in num_cols if col != 'Catalyst_ID']  # exclude ID

# -------------------------------
# 3. Outlier removal using IQR
# -------------------------------
def remove_outliers_iqr(df, columns):
    df_clean = df.copy()
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    return df_clean

df_no_outliers = remove_outliers_iqr(df, num_cols)

# -------------------------------
# 4. Save cleaned dataset
# -------------------------------
output_file = "hydrogen_production_no_outliers.csv"
df_no_outliers.to_csv(output_file, index=False)
print(f"Dataset with outliers removed saved as '{output_file}'")

# -------------------------------
# 5. Display first few rows
# -------------------------------
print(df_no_outliers.head(10))
df_no_outliers