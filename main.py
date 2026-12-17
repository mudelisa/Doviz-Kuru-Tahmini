import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import load_model
from sklearn.model_selection import train_test_split

# Custom imports
from utils.preprocessing import load_data, fill_missing_values, normalize_data
from models.bp_model import create_bp_model, train_bp_model, predict_bp_model
from models.advanced_model import create_lstm_model, train_lstm_model, predict

# Filepaths (Update with your actual paths)
jpy_filepath = './dataset/jpy_eur.csv'
usd_filepath = './dataset/usd_eur.csv'

# Load data
print("Loading data from", jpy_filepath)
jpy_data = load_data(jpy_filepath)
print("Columns in JPY Dataset:", jpy_data.columns)

print("Loading data from", usd_filepath)
usd_data = load_data(usd_filepath)
print("Columns in USD Dataset:", usd_data.columns)

# Select relevant columns
jpy_data = jpy_data[['Euro/Japanese yen (EXR.D.JPY.EUR.SP00.A)']]
usd_data = usd_data[['Euro/US dollar (EXR.D.USD.EUR.SP00.A)']]

# Fill missing values
jpy_data = fill_missing_values(jpy_data)
usd_data = fill_missing_values(usd_data)

# Normalize data
jpy_data, jpy_scaler = normalize_data(jpy_data)
usd_data, usd_scaler = normalize_data(usd_data)

# Prepare features and labels
X_jpy = jpy_data.values[:-1]
y_jpy = jpy_data.values[1:]

X_usd = usd_data.values[:-1]
y_usd = usd_data.values[1:]

# Reshape for LSTM
X_jpy_lstm = X_jpy.reshape((X_jpy.shape[0], 1, X_jpy.shape[1]))
X_usd_lstm = X_usd.reshape((X_usd.shape[0], 1, X_usd.shape[1]))

# Split data
X_jpy_train, X_jpy_val, y_jpy_train, y_jpy_val = train_test_split(X_jpy, y_jpy, test_size=0.2, shuffle=False)
X_usd_train, X_usd_val, y_usd_train, y_usd_val = train_test_split(X_usd, y_usd, test_size=0.2, shuffle=False)

# Train BP Model
print("Training BP models...")
bp_model_jpy = create_bp_model(X_jpy.shape[1])
bp_model_usd = create_bp_model(X_usd.shape[1])

bp_model_jpy = train_bp_model(bp_model_jpy, X_jpy_train, y_jpy_train, X_jpy_val, y_jpy_val, epochs=50, batch_size=32)
bp_model_usd = train_bp_model(bp_model_usd, X_usd_train, y_usd_train, X_usd_val, y_usd_val, epochs=50, batch_size=32)

# Train LSTM Model
print("Training LSTM models...")
lstm_model_jpy = create_lstm_model((X_jpy_lstm.shape[1], X_jpy_lstm.shape[2]))
lstm_model_usd = create_lstm_model((X_usd_lstm.shape[1], X_usd_lstm.shape[2]))

X_jpy_val_lstm = X_jpy_val.reshape((X_jpy_val.shape[0], 1, X_jpy_val.shape[1]))
X_usd_val_lstm = X_usd_val.reshape((X_usd_val.shape[0], 1, X_usd_val.shape[1]))

lstm_model_jpy = train_lstm_model(lstm_model_jpy, X_jpy_lstm, y_jpy, X_jpy_val, y_jpy_val, epochs=50, batch_size=32)
lstm_model_usd = train_lstm_model(lstm_model_usd, X_usd_lstm, y_usd, X_usd_val, y_usd_val, epochs=50, batch_size=32)

# Predict with BP Models
print("Making predictions with BP models...")
bp_predictions_jpy = predict_bp_model(bp_model_jpy, X_jpy)
bp_predictions_usd = predict_bp_model(bp_model_usd, X_usd)

# Predict with LSTM Models
print("Making predictions with LSTM models...")
lstm_predictions_jpy = predict(lstm_model_jpy, X_jpy_lstm)
lstm_predictions_usd = predict(lstm_model_usd, X_usd_lstm)

# Evaluation Metrics
def evaluate_model(y_true, y_pred, currency):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{currency} - MSE: {mse:.6f}, MAE: {mae:.6f}, R2: {r2:.6f}")
    return mse, mae, r2

print("\nEvaluation Results:")
evaluate_model(y_jpy, bp_predictions_jpy, "JPY (BP)")
evaluate_model(y_usd, bp_predictions_usd, "USD (BP)")
evaluate_model(y_jpy, lstm_predictions_jpy, "JPY (LSTM)")
evaluate_model(y_usd, lstm_predictions_usd, "USD (LSTM)")

# Add time labels
jpy_data['Month'] = jpy_data.index.to_period('M')
usd_data['Month'] = usd_data.index.to_period('M')

time_labels_jpy = jpy_data['Month'].astype(str)
time_labels_usd = usd_data['Month'].astype(str)

# Plot function
def plot_predictions_monthly(y_true, y_pred, title, date_index):
    date_index = date_index[:len(y_true)]
    plt.figure(figsize=(12, 6))
    plt.plot(date_index, y_true, label='Actual', linewidth=2)
    plt.plot(date_index, y_pred, label='Predicted', linestyle='--', linewidth=2)
    plt.title(title, fontsize=16)
    plt.xlabel('Date (Month)', fontsize=12)
    plt.ylabel('Normalized Exchange Rate', fontsize=12)

    from pandas.tseries.offsets import MonthBegin
    months = pd.date_range(start=date_index[0], end=date_index[-1], freq='3MS')
    plt.xticks(ticks=months, labels=[d.strftime('%Y-%m') for d in months], rotation=45)

    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# Plot predictions
plot_predictions_monthly(y_jpy, bp_predictions_jpy, "JPY Prediction - BP Model", jpy_data.index)
plot_predictions_monthly(y_jpy, lstm_predictions_jpy, "JPY Prediction - LSTM Model", jpy_data.index)
plot_predictions_monthly(y_usd, bp_predictions_usd, "USD Prediction - BP Model", usd_data.index)
plot_predictions_monthly(y_usd, lstm_predictions_usd, "USD Prediction - LSTM Model", usd_data.index)

# Inverse transform
bp_preds_jpy_inv = jpy_scaler.inverse_transform(bp_predictions_jpy[-5:])
lstm_preds_jpy_inv = jpy_scaler.inverse_transform(lstm_predictions_jpy[-5:])
bp_preds_usd_inv = usd_scaler.inverse_transform(bp_predictions_usd[-5:])
lstm_preds_usd_inv = usd_scaler.inverse_transform(lstm_predictions_usd[-5:])

# Classification section
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score

def classify_predictions(y_true, y_pred, threshold=0.005):
    diff = y_pred - y_true
    return np.where(diff > threshold, 1, np.where(diff < -threshold, -1, 0))

def classify_actuals(y_values, threshold=0.005):
    diff = y_values[1:] - y_values[:-1]
    return np.where(diff > threshold, 1, np.where(diff < -threshold, -1, 0))

def print_classification_metrics(y_true, y_pred, currency, model_name):
    acc = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    print(f"{currency} - {model_name} Model Classification Metrics:")
    print(f"Accuracy: {acc:.4f}, Precision: {precision_macro:.4f}, Recall: {recall_macro:.4f}, F1-score: {f1_macro:.4f}\n")

# Apply classification
y_jpy_classified = classify_actuals(y_jpy, threshold=0.005)
y_usd_classified = classify_actuals(y_usd, threshold=0.005)

bp_classified_jpy = classify_predictions(y_jpy[1:], bp_predictions_jpy[1:], threshold=0.005)
bp_classified_usd = classify_predictions(y_usd[1:], bp_predictions_usd[1:], threshold=0.005)
lstm_classified_jpy = classify_predictions(y_jpy[1:], lstm_predictions_jpy[1:], threshold=0.005)
lstm_classified_usd = classify_predictions(y_usd[1:], lstm_predictions_usd[1:], threshold=0.005)

# Classification metrics (metrics printing is optional)
print_classification_metrics(y_jpy_classified, bp_classified_jpy, "JPY", "BP")
print_classification_metrics(y_usd_classified, bp_classified_usd, "USD", "BP")
print_classification_metrics(y_jpy_classified, lstm_classified_jpy, "JPY", "LSTM")
print_classification_metrics(y_usd_classified, lstm_classified_usd, "USD", "LSTM")

# Display next 5 day predictions
print("\nBP Predictions for JPY/EUR for next 5 days:", bp_preds_jpy_inv)
print("LSTM Predictions for JPY/EUR for next 5 days:", lstm_preds_jpy_inv)
print("BP Predictions for USD/EUR for next 5 days:", bp_preds_usd_inv)
print("LSTM Predictions for USD/EUR for next 5 days:", lstm_preds_usd_inv)

# Save models
bp_model_jpy.save('models/bp_model_jpy.keras')
bp_model_usd.save('models/bp_model_usd.keras')
lstm_model_jpy.save('models/lstm_model_jpy.keras')
lstm_model_usd.save('models/lstm_model_usd.keras')

# BP Classifier usage (if needed)
from models.bp_model import create_classification_model, train_bp_classifier
model = create_classification_model(input_dim=X_jpy_train.shape[1])
model = train_bp_classifier(model, X_jpy_train, y_jpy_train, X_jpy_val, y_jpy_val)

from sklearn.metrics import classification_report

# y_val_pred_prob = model.predict(X_jpy_val)
# y_val_pred = (y_val_pred_prob > 0.5).astype(int)

# print(classification_report(y_jpy_val, y_val_pred))


# Gerçek sınıflar (artış olup olmaması)
y_val_true_binary = (y_jpy_val[1:] > y_jpy_val[:-1]).astype(int).flatten()

# Tahminler
y_val_pred_prob = model.predict(X_jpy_val)
y_val_pred_binary = (y_val_pred_prob > 0.5).astype(int).flatten()

# Uzunluk eşitle
min_len = min(len(y_val_true_binary), len(y_val_pred_binary))
y_val_true_binary = y_val_true_binary[:min_len]
y_val_pred_binary = y_val_pred_binary[:min_len]

print("JPY/EUR wıth BP Classification Report")
print(classification_report(y_val_true_binary, y_val_pred_binary))

#########
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np

# 1. Verileri seç (örnek: JPY - LSTM)
y_pred = lstm_predictions_jpy.flatten()
y_test = y_jpy.flatten()

# 2. Değişim yönü
real_direction = np.where(np.diff(y_test) > 0, 1, 0)
predicted_direction = np.where(np.diff(y_pred) > 0, 1, 0)

# 3. Performans yazdır
print("JPY (LSTM) Classification Report:\n")
print(classification_report(real_direction, predicted_direction, target_names=["Decrease(azalıs)", "Increase(artıs)"]))

print("\nConfusion Matrix:")
print(confusion_matrix(real_direction, predicted_direction))

# 4. Grafik
plt.plot(real_direction, label="Real", marker='o')
plt.plot(predicted_direction, label="Prediction ", marker='x')
plt.title("JPY - LSTM: Real vs Prediction ")
plt.xlabel("Zaman")
plt.ylabel("Direct (0=Decrease(azalıs), 1=increase(artıs))")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

