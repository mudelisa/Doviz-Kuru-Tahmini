# Exchange Rate Prediction with Neural Networks

A Python project that predicts the next business day's EUR/USD and EUR/JPY rates with two different neural networks and compares their results.

![EUR/USD predictions](docs/usd-tahmin.png)

![EUR/JPY predictions](docs/jpy-tahmin.png)

Chart labels are in Turkish: *Gerçek kur* is the actual rate and *Geri yayılımlı ağ* is the feedforward network.

## Models

| Model | Architecture |
|---|---|
| Feedforward network trained with backpropagation (BP) | Two hidden layers with 64 and 32 neurons |
| LSTM | Two LSTM layers with 64 and 32 units |

Both models take the current day's rate and predict the rate of the next business day. There is also a classification model that predicts whether the yen rate will rise by more than 0.5% after 5 business days. It uses moving averages, momentum, volatility and the rates of previous days, and reduces class imbalance with SMOTE.

## Data

Daily reference rates from the European Central Bank (ECB), 2 January 2020 to 9 May 2025, with 1,372 business days for each currency.

## Results

Average percentage error over the last 275 business days. "Today's rate" is a simple baseline that assumes tomorrow's rate will be the same as today's.

| Method | EUR/USD | EUR/JPY |
|---|---|---|
| Feedforward network | 0.33% | 0.51% |
| LSTM | 0.33% | 0.82% |
| Today's rate | 0.33% | 0.50% |

The feedforward network was trained on the first 80% of the data, the LSTM on all of it.

## Files

| File | Purpose |
|---|---|
| `main.py` | Trains and compares the models, draws the charts |
| `models/bp_model.py` | Feedforward network |
| `models/advanced_model.py` | LSTM |
| `models/*.keras` | Trained models |
| `utils/preprocessing.py` | Data preparation and the 5-day classification model |
| `dataset/` | Exchange rate data |

## Technologies

Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, Pandas, NumPy, Matplotlib

## Running the project

```bash
pip install -r requirements.txt
python main.py
```

The charts open one after another. Close each chart window to continue.
