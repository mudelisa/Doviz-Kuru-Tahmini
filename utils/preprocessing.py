import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, roc_auc_score, 
                             precision_recall_curve, auc)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')


# 1. loading data
def load_data(filepath):
    data = pd.read_csv(filepath)
    if "DATE" in data.columns:
        data['DATE'] = pd.to_datetime(data['DATE'])
        data = data.set_index("DATE")
    return data.select_dtypes(include=['float64', 'int64'])


# 2. fill missing values
def fill_missing_values(data):
    return data.ffill().bfill()


# 3. technic features
def add_indicators(df, col):
    df['MA_5'] = df[col].rolling(5).mean()
    df['MA_10'] = df[col].rolling(10).mean()
    df['Momentum'] = df[col] - df[col].shift(5)
    df['Volatility'] = df[col].rolling(5).std()
    return df


# 4. Lag feature
def add_lag_features(df, col, lags=5):
    for i in range(1, lags + 1):
        df[f'{col}_lag_{i}'] = df[col].shift(i)
    return df


# 5. Create labels
def add_labels(df, col, forward_days=5, threshold=0.005):
    df['Future_Price'] = df[col].shift(-forward_days)
    df['Future_Change'] = (df['Future_Price'] - df[col]) / df[col]
    df['Label'] = (df['Future_Change'] > threshold).astype(int)
    return df.dropna()


# 6. Normalize 
def normalize_data(df, scaler=None):
    scaler = scaler or MinMaxScaler()
    scaled = scaler.fit_transform(df)
    return pd.DataFrame(scaled, index=df.index, columns=df.columns), scaler


# 7. Model Create
def create_model(input_dim):
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        BatchNormalization(),
        Dropout(0.3),
        Dense(32, activation='relu'),
        BatchNormalization(),
        Dropout(0.3),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer=Adam(0.0005),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model


# Ana işlem bloğu
filepath = './dataset/jpy_eur.csv'
price_col = 'Euro/Japanese yen (EXR.D.JPY.EUR.SP00.A)'

# Veri işleme
df = load_data(filepath)
df = fill_missing_values(df)
df = add_indicators(df, price_col)
df = add_lag_features(df, price_col)
df = add_labels(df, price_col)

# Girdi / Etiket ayırma
features = [col for col in df.columns if col not in ['Label', 'Future_Price', 'Future_Change']]
X, y = df[features], df['Label']

# devided to the time serie
split_index = int(len(df) * 0.7)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Normalization
X_train_scaled, scaler = normalize_data(X_train)
X_test_scaled, _ = normalize_data(X_test, scaler)

# SMOTE w balance
X_resampled, y_resampled = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)

# Model training
model = create_model(X_resampled.shape[1])
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_resampled, y_resampled,
    validation_data=(X_test_scaled, y_test),
    epochs=100,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# Loss graphic
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Training vs Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Değerlendirme
y_pred_probs = model.predict(X_test_scaled)
y_pred = np.argmax(y_pred_probs, axis=1)

print("JPY/EUR Classification")

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

roc_auc = roc_auc_score(y_test, y_pred_probs[:, 1])
precision, recall, _ = precision_recall_curve(y_test, y_pred_probs[:, 1])
pr_auc = auc(recall, precision)

print(f"ROC-AUC: {roc_auc:.4f}")
print(f"PR-AUC: {pr_auc:.4f}")
print("\nTest Set Class Distribution:\n", y_test.value_counts())
