# Bitcoin Price Predictor

Aplikasi dashboard prediksi harga Bitcoin berbasis Python, LSTM multi-output, dan web interface HTML/CSS/JavaScript.

## Fitur

- Prediksi arah harga Bitcoin.
- Prediksi target harga berbasis regresi log-return.
- Live price dari CoinGecko.
- Dashboard web dengan candlestick chart dan grafik prediksi vs aktual.

## Cara Menjalankan

```powershell
cd D:\btc-predictor
python -m venv .venv
.\.venv\Scripts\pip install tensorflow yfinance scikit-learn pandas joblib
.\.venv\Scripts\python -u app.py
```

Lalu buka browser:

```text
http://127.0.0.1:8000/index.html
```

## File Utama

- `app.py` - backend API, training/loading model, dan server web.
- `index.html` - tampilan dashboard.
- `feature_utils.py` - fungsi indikator teknikal dan preprocessing data.
- `retrain.py` - script retraining model.
- `check_app.py` - script pengecekan output API/model.
