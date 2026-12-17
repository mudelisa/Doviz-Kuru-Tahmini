import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error


# --- VERİ HAZIRLAMA --- #

def create_sequences(data, window_size=10):
    """
    Kayar pencere (sliding window) yöntemiyle veri dizileri oluşturur.
    """
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])
    return np.array(X), np.array(y)


def normalize_data(X_train, X_test):
    """
    Eğitim ve test verisini standartlaştırır (z-score).
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled


# --- MODEL OLUŞTURMA --- #

def create_lstm_model(input_shape):
    """
    LSTM tabanlı regresyon modeli oluşturur.
    """
    model = Sequential([
        LSTM(64, activation='relu', return_sequences=True, input_shape=input_shape),
        LSTM(32, activation='relu'),
        Dense(1, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


# --- MODEL EĞİTİMİ --- #

def train_lstm_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32):
    """
    LSTM modelini eğitir ve eğitim/validasyon kaybını görselleştirir.
    """
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stopping],
        verbose=1
    )

    plot_loss(history)
    return model


def plot_loss(history):
    """
    Eğitim ve doğrulama kaybını çiz.
    """
    plt.figure(figsize=(8, 4))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# --- TAHMİN VE DEĞERLENDİRME --- #

def predict(model, X_test):
    """
    Test verisi ile tahmin üretir.
    """
    return model.predict(X_test)


def evaluate_regression(y_true, y_pred):
    """
    Regresyon performansını değerlendirir.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)

    print(f'MSE  : {mse:.4f}')
    print(f'RMSE : {rmse:.4f}')
    print(f'MAE  : {mae:.4f}')

    return mse, rmse, mae
