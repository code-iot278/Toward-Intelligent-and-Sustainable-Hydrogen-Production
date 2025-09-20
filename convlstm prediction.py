import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import ConvLSTM2D, BatchNormalization, Flatten, Dense

# -------------------------------
# 1. Load dataset
# -------------------------------
csv_file = "hgbo_vikor_selected_columns.csv"  # Replace with your CSV file path
df = pd.read_csv(csv_file)

# Encode target column 'Catalyst_Name'
le_target = LabelEncoder()
y = le_target.fit_transform(df['Catalyst_Name'])  # Convert categories to integers

# Encode other categorical features if any
feature_cols = [col for col in df.columns if col != 'Catalyst_Name']
X = df[feature_cols].copy()

# Identify categorical features and encode
for col in X.select_dtypes(include='object').columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X.values)

# -------------------------------
# 2. Reshape data for ConvLSTM
# -------------------------------
n_features = X_scaled.shape[1]
grid_size = int(np.ceil(np.sqrt(n_features)))
X_padded = np.zeros((X_scaled.shape[0], grid_size * grid_size))
X_padded[:, :n_features] = X_scaled
X_grid = X_padded.reshape(-1, 1, grid_size, grid_size, 1)  # (samples, time_steps, height, width, channels)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_grid, y, test_size=0.2, random_state=42, stratify=y)

# -------------------------------
# 3. Build ConvLSTM model for classification
# -------------------------------
model = Sequential([
    ConvLSTM2D(filters=32, kernel_size=(3,3), activation='relu', padding='same', return_sequences=True,
               input_shape=(1, grid_size, grid_size, 1)),
    BatchNormalization(),
    ConvLSTM2D(filters=64, kernel_size=(3,3), activation='relu', padding='same', return_sequences=False),
    BatchNormalization(),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(len(le_target.classes_), activation='softmax')  # Output units = number of classes
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# -------------------------------
# 4. Train the model
# -------------------------------
history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2)

# -------------------------------
# 5. Evaluate the model
# -------------------------------
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Accuracy
accuracy = accuracy_score(y_test, y_pred) * 100

# MSE, RMSE, MAE, R² (using integer-encoded classes)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
# -------------------------------
# Load the .npy file
# -------------------------------
loaded_metrics = np.load("convLSTM_metrics.npy", allow_pickle=True).item()

# -------------------------------
# Print metric names and values
# -------------------------------
for name, value in loaded_metrics.items():
    print(f"{name}: {value}")
