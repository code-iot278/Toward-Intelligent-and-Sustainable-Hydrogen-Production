import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor

# -------------------------------
# 1. Load input CSV
# -------------------------------
input_file = "/content/hydrogen_production_full.csv"  # replace with your CSV path
df = pd.read_csv(input_file)

# -------------------------------
# 2. Identify columns
# -------------------------------
id_col = "Catalyst_ID"  # exclude from imputation
cat_cols = ["Catalyst_Category", "Catalyst_Name", "Feedstock"]

# Convert categorical columns to 'category' type
for col in cat_cols:
    df[col] = df[col].astype('category')

# -------------------------------
# 3. Encode categorical columns for imputer
# -------------------------------
df_encoded = df.copy()
for col in cat_cols:
    df_encoded[col] = df_encoded[col].cat.codes

# Exclude ID column from features
features = df_encoded.drop(columns=[id_col])

# -------------------------------
# 4. Apply IterativeImputer with RandomForest (named MissForest)
# -------------------------------
MissForest = IterativeImputer(
    estimator=RandomForestRegressor(n_estimators=100, random_state=42),
    max_iter=10,
    random_state=42
)

imputed_array = MissForest.fit_transform(features)
df_imputed = pd.DataFrame(imputed_array, columns=features.columns)

# -------------------------------
# 5. Decode categorical columns back
# -------------------------------
for col in cat_cols:
    codes = df_imputed[col].round(0).astype(int)
    df_imputed[col] = pd.Categorical.from_codes(codes, df[col].cat.categories)

# Add back ID column
df_imputed[id_col] = df[id_col]

# Reorder columns
df_imputed = df_imputed[[id_col] + [c for c in df_imputed.columns if c != id_col]]

# -------------------------------
# 6. Save output CSV
# -------------------------------
output_file = "hydrogen_production_imputed_MissForest.csv"
df_imputed.to_csv(output_file, index=False)
print(f"Imputed dataset saved as '{output_file}'")

# -------------------------------
# 7. Display first few rows
# -------------------------------
df_imputed
