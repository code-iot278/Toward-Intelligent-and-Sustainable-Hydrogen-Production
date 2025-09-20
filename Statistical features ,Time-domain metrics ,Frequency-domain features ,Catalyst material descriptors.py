# -------------------------------
# 1. Imports
# -------------------------------
import pandas as pd
import numpy as np
from scipy.stats import skew, kurtosis
from scipy.fft import fft
import re

# -------------------------------
# 2. Load dataset
# -------------------------------
input_file = "hydrogen_production_zscore.csv"  # replace with your path
df = pd.read_csv(input_file)

# -------------------------------
# 3. Catalyst Material Descriptors
# -------------------------------
# One-hot encode categorical columns
df = pd.get_dummies(df, columns=['Catalyst_Category', 'Feedstock'], drop_first=True)

# Derived operational features
df['Conversion_per_min'] = df['Conversion (%)'] / df['Reaction_Time (min)']
df['Yield_per_min'] = df['Yield_H2 (mmol/g_cat/h)'] / df['Reaction_Time (min)']
df['Selectivity_efficiency'] = df['Selectivity (%)'] / df['Conversion (%)']
df['Yield_to_Byproducts'] = df['Yield_H2 (mmol/g_cat/h)'] / (df['Byproducts (%)'] + 1e-6)
df['Yield_to_Stability'] = df['Yield_H2 (mmol/g_cat/h)'] / df['Stability (h)']
df['Temp_Pressure_interaction'] = df['Temperature (°C)'] * df['Pressure (bar)']

# Simple chemical descriptors from Catalyst_Name (like LaCoO3)
def parse_formula(formula):
    elements = re.findall(r'([A-Z][a-z]?)(\d*)', formula)
    num_atoms = sum([int(e[1]) if e[1] else 1 for e in elements])
    ratios = {e[0]: int(e[1]) if e[1] else 1 for e in elements}
    return pd.Series([num_atoms] + list(ratios.values()))

df[['Num_Atoms', 'Element1', 'Element2', 'Element3']] = df['Catalyst_Name'].apply(parse_formula)

# -------------------------------
# 4. Statistical Features
# -------------------------------
# Mean, std, variance, skewness, kurtosis for numeric columns
numeric_cols = ['Temperature (°C)','Pressure (bar)','Reaction_Time (min)',
                'Conversion (%)','Selectivity (%)','Yield_H2 (mmol/g_cat/h)','Stability (h)','Byproducts (%)']

for col in numeric_cols:
    df[f'{col}_mean'] = df[col].mean()
    df[f'{col}_std'] = df[col].std()
    df[f'{col}_var'] = df[col].var()
    df[f'{col}_skew'] = skew(df[col])
    df[f'{col}_kurt'] = kurtosis(df[col])

# -------------------------------
# 5. Time-Domain Metrics (for each numeric column)
# -------------------------------
for col in numeric_cols:
    df[f'{col}_RMS'] = np.sqrt(np.mean(df[col]**2))
    df[f'{col}_peak_to_peak'] = df[col].max() - df[col].min()
    df[f'{col}_mean_abs'] = np.mean(np.abs(df[col]))
    df[f'{col}_zcr'] = ((df[col][:-1] * df[col][1:]) < 0).sum()  # Zero-crossing rate

# -------------------------------
# 6. Frequency-Domain Features (FFT-based)
# -------------------------------
for col in numeric_cols:
    sig = df[col].values
    fft_vals = np.abs(fft(sig))
    df[f'{col}_fft_mean'] = np.mean(fft_vals)
    df[f'{col}_fft_std'] = np.std(fft_vals)
    df[f'{col}_fft_max'] = np.max(fft_vals)
    df[f'{col}_fft_entropy'] = -np.sum((fft_vals/np.sum(fft_vals))*np.log2((fft_vals/np.sum(fft_vals))+1e-6))

# -------------------------------
# 7. Save enhanced dataset
# -------------------------------
output_file = "hydrogen_production_features_full.csv"
df.to_csv(output_file, index=False)
print("All features extracted and saved to:", output_file)
df