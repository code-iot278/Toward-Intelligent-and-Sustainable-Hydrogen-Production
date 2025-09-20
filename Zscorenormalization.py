import pandas as pd
from sklearn.preprocessing import StandardScaler

# -------------------------------
# 1. Load the dataset
# -------------------------------
input_file = "hydrogen_production_no_outliers.csv"  # use your cleaned CSV
df = pd.read_csv(input_file)

# -------------------------------
# 2. Identify numerical columns
# -------------------------------
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
num_cols = [col for col in num_cols if col != 'Catalyst_ID']  # exclude ID

# -------------------------------
# 3. Apply Z-score normalization
# -------------------------------
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# -------------------------------
# 4. Save normalized dataset
# -------------------------------
output_file = "hydrogen_production_zscore.csv"
df.to_csv(output_file, index=False)
print(f"Z-score normalized dataset saved as '{output_file}'")

# -------------------------------
# 5. Display first few rows
# -------------------------------
df
