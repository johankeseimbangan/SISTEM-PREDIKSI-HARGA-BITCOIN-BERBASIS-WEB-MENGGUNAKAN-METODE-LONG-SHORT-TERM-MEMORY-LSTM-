import json
import os
import socket
import ssl
import urllib.request
import urllib.error
import threading

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import yfinance as yf
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error, precision_score, recall_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam

# Menggunakan library bawaan Python untuk server API & Web HTML
from http.server import BaseHTTPRequestHandler, HTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'saved_lstm_multitask.keras')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.joblib')
TARGET_SCALER_PATH = os.path.join(BASE_DIR, 'target_scaler.joblib')
CLASS_HISTORY_PATH = os.path.join(BASE_DIR, 'training_history_multitask.joblib')
INDEX_PATH = os.path.join(BASE_DIR, 'index.html')
YFINANCE_CACHE_DIR = os.path.join(BASE_DIR, '.yfinance-cache')
TIME_STEP = 60
EPOCHS = 80
BATCH_SIZE = 32
MODEL_CACHE = {}
ENGINE_STATE = {'status': 'idle', 'error': None}
LIVE_PRICE_CACHE = {'price': None, 'source': None}
CLASSIFICATION_LOSS_WEIGHT = 1.0
REGRESSION_LOSS_WEIGHT = 0.5
HOLD_LOWER_THRESHOLD = 0.45
HOLD_UPPER_THRESHOLD = 0.55
TARGET_MODE = 'next_log_return_v2'

try:
    os.makedirs(YFINANCE_CACHE_DIR, exist_ok=True)
    if hasattr(yf, 'set_tz_cache_location'):
        yf.set_tz_cache_location(YFINANCE_CACHE_DIR)
except Exception as e:
    print(f'[WARN] Tidak bisa mengatur cache yfinance: {e}', flush=True)

# Pastikan fungsi ini tersedia di file feature_utils.py kamu
try:
    from feature_utils import compute_technical_indicators, extract_features, scale_features, scale_target
except ImportError:
    from sklearn.preprocessing import MinMaxScaler
    def compute_technical_indicators(df):
        df['MA'] = df['Close'].rolling(window=14).mean()
        df['EMA14'] = df['Close'].ewm(span=14, adjust=False).mean()
        df['RSI'] = 50.0  
        df['MACD'] = 0.0
        df['WR'] = -50.0
        df['ATR'] = 1.0
        df['pct_change'] = df['Close'].pct_change()
        return df
    def extract_features(df):
        data = df.copy()
        data['LogReturn'] = np.log(data['Close'] / data['Close'].shift(1))
        data['NextLogReturn'] = data['LogReturn'].shift(-1)
        data['NextClose'] = data['Close'].shift(-1)
        return data.dropna()
    def scale_features(data, feature_columns, fit_scaler=True, scaler=None):
        if fit_scaler:
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data[feature_columns].values)
        else:
            scaled_data = scaler.transform(data[feature_columns].values)
        return scaled_data, scaler
    def scale_target(data, target_column, fit_scaler=True, scaler=None):
        if fit_scaler:
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_target = scaler.fit_transform(data[[target_column]].values).flatten()
        else:
            scaled_target = scaler.transform(data[[target_column]].values).flatten()
        return scaled_target, scaler

# ==========================================
# PERFORMANCE OPTIMIZED PIPELINE (LSTM AI)
# ==========================================

def create_sequences(dataset, labels, time_step=60):
    X, y = [], []
    for i in range(len(dataset) - time_step + 1):
        X.append(dataset[i:(i + time_step)])
        y.append(labels[i + time_step - 1])
    return np.array(X), np.array(y)

def weighted_sparse_categorical_crossentropy(class_weights):
    class_weights = tf.constant(class_weights, dtype=tf.float32)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(reduction=tf.keras.losses.Reduction.NONE)

    def loss(y_true, y_pred):
        y_true_int = tf.cast(tf.squeeze(y_true), tf.int32)
        per_sample = loss_fn(y_true, y_pred)
        sample_weights = tf.gather(class_weights, y_true_int)
        return tf.reduce_mean(per_sample * sample_weights)

    return loss


def build_multitask_model(time_step, num_features, class_weights=None):
    inputs = Input(shape=(time_step, num_features))
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = LSTM(32, return_sequences=False)(x)
    x = Dropout(0.15)(x)

    classification_branch = Dense(32, activation='relu')(x)
    classification_output = Dense(2, activation='softmax', name='classification')(classification_branch)

    regression_branch = Dense(16, activation='relu')(x)
    regression_output = Dense(1, activation='linear', name='regression')(regression_branch)

    model = Model(inputs=inputs, outputs=[classification_output, regression_output])
    classification_loss = 'sparse_categorical_crossentropy'
    if class_weights is not None:
        classification_loss = weighted_sparse_categorical_crossentropy(class_weights)

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss={
            'classification': classification_loss,
            'regression': tf.keras.losses.Huber(delta=1.0)
        },
        loss_weights={'classification': CLASSIFICATION_LOSS_WEIGHT, 'regression': REGRESSION_LOSS_WEIGHT},
        metrics={
            'classification': 'accuracy',
            'regression': 'mae'
        }
    )
    return model


def fetch_yfinance_history(ticker='BTC-USD', period='7d', interval='1d'):
    try:
        df = yf.download(
            ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False
        )
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        df = df.dropna(subset=['Close'])
        if df.empty:
            return None
        return df
    except Exception:
        return None


def load_market_data(period='5y'):
    df = fetch_yfinance_history('BTC-USD', period=period, interval='1d')
    if df is None or df.empty:
        try:
            df = yf.download('BTC-USD', period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.index = pd.to_datetime(df.index)
        except Exception:
            raise RuntimeError('Gagal menarik data pasar dari yfinance.')
    return df


def fetch_realtime_history(days=90):
    """
    Fetch real-time OHLCV data from yfinance or CoinGecko API for the last N days.
    Returns a list of daily candles with OHLCV.
    """
    yf_df = fetch_yfinance_history('BTC-USD', period=f'{max(days, 7)}d', interval='1d')
    if yf_df is not None and not yf_df.empty:
        candles = []
        tail = yf_df.tail(days)
        previous_close = None
        for idx, row in tail.iterrows():
            close_price = float(row['Close'])
            open_price = float(row['Open']) if 'Open' in row and not pd.isna(row['Open']) else close_price
            high_price = float(row['High']) if 'High' in row and not pd.isna(row['High']) else max(open_price, close_price)
            low_price = float(row['Low']) if 'Low' in row and not pd.isna(row['Low']) else min(open_price, close_price)
            pct_change = (
                ((close_price - previous_close) / previous_close) * 100.0
                if previous_close and previous_close > 0 else 0.0
            )
            candle = {
                'date': idx.date(),
                'open': open_price,
                'high': high_price,
                'low': low_price,
                'close': close_price,
                'volume': float(row['Volume']) if 'Volume' in row and not pd.isna(row['Volume']) else 0.0,
                'pct_change': pct_change
            }
            candles.append(candle)
            previous_close = close_price
        if candles:
            return candles

    try:
        url = f'https://api.coingecko.com/api/v3/coins/bitcoin/market_chart?vs_currency=usd&days={days}&interval=daily'
        request = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'Accept': 'application/json'
        })
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        with urllib.request.urlopen(request, timeout=10, context=ctx) as response:
            raw = response.read()
            if not raw:
                return None
            try:
                payload = json.loads(raw.decode('utf-8', errors='ignore'))
            except ValueError:
                return None
            
            prices = payload.get('prices', [])
            volumes = payload.get('total_volumes', [])
            
            if len(prices) < 2:
                return None
            
            candles = []
            for i in range(0, len(prices) - 1):
                ts_ms = prices[i][0]
                close = float(prices[i][1])
                next_close = float(prices[i + 1][1])
                volume = float(volumes[i][1]) if i < len(volumes) else 0.0
                
                date = pd.to_datetime(ts_ms, unit='ms').date()
                
                candles.append({
                    'date': date,
                    'close': close,
                    'next_close': next_close,
                    'volume': volume
                })
            
            return candles
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError, ssl.SSLError, ConnectionResetError, socket.timeout, socket.error, OSError):
        return None

def prepare_training_data(period='5y', time_step=TIME_STEP):
    df = load_market_data(period)
    data = compute_technical_indicators(df.copy())
    data = extract_features(data)

    if len(data) < time_step * 2:
        raise ValueError("Data pasar tidak cukup untuk pemrosesan.")

    data['Direction'] = np.where(data['NextLogReturn'] > 0, 1, 0)
    data['NextClose'] = data['Close'].shift(-1)
    data.dropna(inplace=True)

    feature_columns = [
        'Close', 'Volume', 'MA', 'EMA14', 'RSI', 'MACD',
        'WR', 'ATR', 'pct_change', 'LogReturn'
    ]

    split_idx = int(len(data) * 0.8)
    train_df = data.iloc[:split_idx].copy()
    test_df = data.iloc[split_idx:].copy()

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(train_df[feature_columns].values)
    scaled_data = scaler.transform(data[feature_columns].values)

    target_scaler = StandardScaler()
    scaled_target = np.empty(len(data), dtype=float)
    scaled_target[:split_idx] = target_scaler.fit_transform(train_df[['NextLogReturn']].values).flatten()
    scaled_target[split_idx:] = target_scaler.transform(test_df[['NextLogReturn']].values).flatten()
    target_scaler.target_mode = TARGET_MODE

    X_train, y_train = create_sequences(
        scaled_data[:split_idx],
        data['Direction'].values[:split_idx],
        time_step=time_step
    )
    test_start_idx = split_idx - time_step + 1
    X_test, y_test = create_sequences(
        scaled_data[test_start_idx:],
        data['Direction'].values[test_start_idx:],
        time_step=time_step
    )
    _, y_reg_train = create_sequences(
        scaled_data[:split_idx],
        scaled_target[:split_idx],
        time_step=time_step
    )
    _, y_reg_test = create_sequences(
        scaled_data[test_start_idx:],
        scaled_target[test_start_idx:],
        time_step=time_step
    )
    test_label_indices = np.arange(split_idx, split_idx + len(y_test))

    return {
        'data': data,
        'scaled_data': scaled_data,
        'scaler': scaler,
        'target_scaler': target_scaler,
        'feature_columns': feature_columns,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_reg_train': y_reg_train,
        'y_reg_test': y_reg_test,
        'test_label_indices': test_label_indices,
        'feature_count': X_train.shape[2],
        'target_mode': TARGET_MODE
    }

def get_trained_model(prepared, time_step=TIME_STEP):
    class_balance = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(prepared['y_train']),
        y=prepared['y_train']
    )
    model = build_multitask_model(time_step, prepared['feature_count'], class_weights=class_balance)
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=0)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0)
    history = model.fit(
        prepared['X_train'],
        {
            'classification': prepared['y_train'],
            'regression': prepared['y_reg_train']
        },
        validation_split=0.15,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    return model, history


def is_target_scaler_valid(target_scaler, data):
    if getattr(target_scaler, 'target_mode', None) != TARGET_MODE:
        return False
    if getattr(target_scaler, 'n_features_in_', None) != 1:
        return False
    data_min = getattr(target_scaler, 'data_min_', None)
    data_mean = getattr(target_scaler, 'mean_', None)
    data_scale = getattr(target_scaler, 'scale_', None)
    if data_min is not None:
        return False
    if data_mean is None or data_scale is None:
        return False
    if not np.isfinite(data_mean[0]) or not np.isfinite(data_scale[0]):
        return False
    if float(data_scale[0]) <= 0.0:
        return False
    return True


def initialize_engine():
    if MODEL_CACHE:
        return

    ENGINE_STATE['status'] = 'initializing'
    ENGINE_STATE['error'] = None
    prepared = prepare_training_data()
    model, scaler, target_scaler, history = get_or_load_model(prepared)

    MODEL_CACHE['prepared'] = prepared
    MODEL_CACHE['model'] = model
    MODEL_CACHE['scaler'] = scaler
    MODEL_CACHE['target_scaler'] = target_scaler
    MODEL_CACHE['history'] = history
    ENGINE_STATE['status'] = 'ready'


def initialize_engine_background():
    try:
        initialize_engine()
    except Exception as e:
        ENGINE_STATE['status'] = 'error'
        ENGINE_STATE['error'] = str(e)
        print(f'[INIT] Engine initialization failed: {e}', flush=True)
        import traceback
        traceback.print_exc() # Ini akan memunculkan error aslinya di terminal Anda!

def get_or_load_model(prepared, time_step=TIME_STEP):
    history = None

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) and os.path.exists(TARGET_SCALER_PATH):
        scaler = joblib.load(SCALER_PATH)
        target_scaler = joblib.load(TARGET_SCALER_PATH)

        feature_mismatch = getattr(scaler, 'n_features_in_', None) != prepared['feature_count']
        target_scaler_invalid = not is_target_scaler_valid(target_scaler, prepared['data'])

        if feature_mismatch or target_scaler_invalid:
            for path in [MODEL_PATH, SCALER_PATH, TARGET_SCALER_PATH, CLASS_HISTORY_PATH]:
                if os.path.exists(path):
                    os.remove(path)
        else:
            model = load_model(MODEL_PATH, compile=False)
            if os.path.exists(CLASS_HISTORY_PATH):
                history = joblib.load(CLASS_HISTORY_PATH)
            return model, scaler, target_scaler, history

    model, history_obj = get_trained_model(prepared, time_step)
    model.save(MODEL_PATH)
    joblib.dump(prepared['scaler'], SCALER_PATH)
    joblib.dump(prepared['target_scaler'], TARGET_SCALER_PATH)
    joblib.dump(history_obj.history, CLASS_HISTORY_PATH)
    return model, prepared['scaler'], prepared['target_scaler'], history_obj.history


def build_prediction_history(prepared, model, time_step=TIME_STEP, lookback=150):
    X_test = prepared['X_test']
    test_outputs = model.predict(X_test, verbose=0)
    test_probs = test_outputs[0]
    reg_preds = test_outputs[1].flatten()

    actual_prices, predicted_prices = _prices_from_scaled_returns(
        prepared,
        prepared['y_reg_test'],
        reg_preds
    )

    history = []
    start_index = max(0, len(predicted_prices) - lookback)
    for idx in range(start_index, len(predicted_prices)):
        overall_idx = int(prepared['test_label_indices'][idx])
        source_row = prepared['data'].iloc[overall_idx]
        actual_price = float(actual_prices[idx])
        predicted_price = float(predicted_prices[idx])
        prob_up = float(test_probs[idx, 1])
        direction = 'UP' if prob_up >= HOLD_UPPER_THRESHOLD else 'DOWN' if prob_up <= HOLD_LOWER_THRESHOLD else 'HOLD'

        history.append({
            'tanggal': source_row.name.strftime('%Y-%m-%d'),
            'actual_close': actual_price,
            'predicted_close': predicted_price,
            'probability': prob_up,
            'direction': direction
        })
    return history


def _get_latest_input_window(prepared, time_step=TIME_STEP):
    if prepared['scaled_data'].shape[0] < time_step:
        raise ValueError(
            f"Data scaled terakhir tidak cukup untuk membuat window input {time_step}."
        )
    window = prepared['scaled_data'][-time_step:]
    return window.reshape(1, time_step, prepared['feature_count'])


def _inverse_transform_log_return(scaled_return, target_scaler):
    scaled_return = np.asarray(scaled_return, dtype=float)
    if scaled_return.ndim == 0:
        scaled_return = scaled_return.reshape(1, 1)
    elif scaled_return.ndim == 1:
        scaled_return = scaled_return.reshape(-1, 1)
    return target_scaler.inverse_transform(scaled_return).flatten()


def _prices_from_scaled_returns(prepared, actual_scaled_returns, predicted_scaled_returns):
    label_indices = prepared['test_label_indices']
    base_prices = prepared['data']['Close'].iloc[label_indices].astype(float).values
    actual_returns = _inverse_transform_log_return(actual_scaled_returns, prepared['target_scaler'])
    predicted_returns = _inverse_transform_log_return(predicted_scaled_returns, prepared['target_scaler'])
    actual_prices = base_prices * np.exp(actual_returns)
    predicted_prices = base_prices * np.exp(predicted_returns)
    return actual_prices, predicted_prices


def fetch_live_price():
    source = 'coingecko'
    url = 'https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd'
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        request = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
            'Accept': 'application/json',
            'Connection': 'close'
        })
        with urllib.request.urlopen(request, timeout=10, context=ctx) as response:
            raw = response.read()
            if raw:
                payload = json.loads(raw.decode('utf-8', errors='ignore'))
                if isinstance(payload, dict):
                    price = payload.get('bitcoin', {}).get('usd')
                    if price is not None:
                        LIVE_PRICE_CACHE['price'] = float(price)
                        LIVE_PRICE_CACHE['source'] = source
                        return float(price), source
    except (urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError, ssl.SSLError, ConnectionResetError, socket.timeout, socket.error, OSError):
        pass

    if LIVE_PRICE_CACHE['price'] is not None:
        return LIVE_PRICE_CACHE['price'], f"{LIVE_PRICE_CACHE['source']}_cached"
    return None, None


def fetch_binance_price():
    return fetch_live_price()


def generate_api_data():
    # If the engine is not yet initialized, return a lightweight
    # initializing payload so requests don't block or reset.
    if not MODEL_CACHE:
        init_status = ENGINE_STATE.get('status') or 'initializing'
        init_error = ENGINE_STATE.get('error')
        return {
            'metrics': {
                'signal': 'INIT ERROR' if init_error else 'INITIALIZING',
                'confidence': 0.0,
                'directional_accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'trade_count': 0,
                'signal_probability': 0.0,
                'current_close': None,
                'price_target': None,
                'target_gap': None,
                'target_gap_pct': None,
                'regression_mae': None,
                'regression_rmse': None,
                'confusion_matrix': [[0, 0], [0, 0]],
                'training_epochs_run': 0,
                'price_source': 'init_error' if init_error else init_status,
                'initialization_error': init_error,
                'model_file': os.path.basename(MODEL_PATH),
                'feature_columns': []
            },
            'historis': [],
            'prediction_history': [],
            'chart_data': [],
            'loss_history': [],
            'val_loss_history': [],
            'reg_loss_history': [],
            'reg_val_loss_history': []
        }

    prepared = MODEL_CACHE['prepared']
    model = MODEL_CACHE['model']
    history = MODEL_CACHE.get('history')

    X_test = prepared['X_test']
    y_test = prepared['y_test']

    test_outputs = model.predict(X_test, verbose=0)
    test_probs, test_regression = test_outputs[0], test_outputs[1]
    test_preds = np.argmax(test_probs, axis=1)
    directional_accuracy = float(accuracy_score(y_test, test_preds))
    confusion = confusion_matrix(y_test, test_preds)
    trade_count = int(len(y_test))

    tn, fp, fn, tp = (confusion.ravel() if confusion.size == 4 else (0, 0, 0, 0))
    precision = float((tp / (tp + fp)) if (tp + fp) > 0 else 0.0)
    recall = float((tp / (tp + fn)) if (tp + fn) > 0 else 0.0)
    confusion = confusion.tolist()

    actual_prices, predicted_prices = _prices_from_scaled_returns(
        prepared,
        prepared['y_reg_test'],
        test_regression.flatten()
    )

    regression_mae = float(mean_absolute_error(actual_prices, predicted_prices))
    regression_rmse = float(np.sqrt(mean_squared_error(actual_prices, predicted_prices)))

    latest_window = _get_latest_input_window(prepared, TIME_STEP)
    latest_outputs = model.predict(latest_window, verbose=0)
    latest_probs, latest_regression = latest_outputs[0], latest_outputs[1]
    next_prob = float(latest_probs[0, 1])
    predicted_next_return = float(_inverse_transform_log_return(latest_regression[0, 0], prepared['target_scaler'])[0])
    latest_base_close = float(prepared['data']['Close'].iloc[-1])
    price_target = float(latest_base_close * np.exp(predicted_next_return))

    live_price, price_source = fetch_binance_price()
    if live_price is not None:
        current_close = float(live_price)
    else:
        current_close = float(prepared['data']['Close'].iloc[-1])
        price_source = 'latest_market_close_fallback'

    # debug log to help investigate price discrepancies
    print('=' * 50, flush=True)
    print('PRICE SOURCE:', price_source, flush=True)
    print('LIVE PRICE:', live_price, flush=True)
    print('CURRENT CLOSE:', current_close, flush=True)
    print('=' * 50, flush=True)

    prob_up = next_prob
    prob_down = 1.0 - next_prob
    confidence = float(round(max(prob_up, prob_down) * 100.0, 2))
    if confidence < 55.0:
        signal = 'LOW CONFIDENCE'
    else:
        signal = 'UP' if prob_up >= HOLD_UPPER_THRESHOLD else 'DOWN' if prob_up <= HOLD_LOWER_THRESHOLD else 'HOLD'

    if current_close is not None:
        target_gap = float(round(price_target - current_close, 2))
        target_gap_pct = float(round((target_gap / current_close) * 100.0, 2))
    else:
        target_gap = None
        target_gap_pct = None

    historis_list = []
    realtime_history = fetch_realtime_history(days=90)
    
    if realtime_history and len(realtime_history) > 1:
        for candle in realtime_history[-90:]:
            date_str = str(candle['date'])
            close_price = candle['close']
            volume = candle['volume']
            
            historis_list.append({
                'tanggal': date_str,
                'open': float(candle.get('open', close_price)),
                'high': float(candle.get('high', close_price)),
                'low': float(candle.get('low', close_price)),
                'close': close_price,
                'volume': volume,
                'ma': close_price,
                'rsi': 50.0,
                'ema14': close_price,
                'macd': 0.0,
                'wr': -50.0,
                'atr': close_price * 0.02,
                'pct_change': float(candle.get('pct_change', 0.0))
            })
    else:
        tail_data = prepared['data'].tail(90)
        for idx, row in tail_data.iterrows():
            historis_list.append({
                'tanggal': idx.strftime('%Y-%m-%d'),
                'open': float(row['Open']),
                'high': float(row['High']),
                'low': float(row['Low']),
                'close': float(row['Close']),
                'volume': float(row['Volume']),
                'ma': float(row['MA']),
                'rsi': float(row['RSI']),
                'ema14': float(row['EMA14']),
                'macd': float(row['MACD']),
                'wr': float(row['WR']),
                'atr': float(row['ATR']),
                'pct_change': float(row['pct_change'])
            })

    prediction_history = build_prediction_history(prepared, model, time_step=TIME_STEP, lookback=100)

    chart_data = []
    for pred in prediction_history:
        chart_data.append({
            'date': pred['tanggal'],
            'actual': pred['actual_close'],
            'predicted': pred['predicted_close']
        })

    loss_history = []
    val_loss_history = []
    reg_loss_history = []
    reg_val_loss_history = []
    if history is not None:
        hist_dict = history if isinstance(history, dict) else getattr(history, 'history', None)
        if isinstance(hist_dict, dict):
            loss_history = hist_dict.get('loss') or hist_dict.get('classification_loss') or []
            val_loss_history = hist_dict.get('val_loss') or hist_dict.get('val_classification_loss') or []
            reg_loss_history = hist_dict.get('regression_loss') or hist_dict.get('regression_mae') or hist_dict.get('regression') or []
            reg_val_loss_history = hist_dict.get('val_regression_loss') or hist_dict.get('val_regression_mae') or hist_dict.get('val_regression') or []
            if not loss_history:
                c = hist_dict.get('classification_loss')
                r = hist_dict.get('regression_loss')
                if c and r and len(c) == len(r):
                    try:
                        loss_history = [float(ci) + float(ri) for ci, ri in zip(c, r)]
                    except Exception:
                        loss_history = []
        else:
            try:
                loss_history = list(getattr(history, 'loss', []))
                val_loss_history = list(getattr(history, 'val_loss', []))
            except Exception:
                loss_history = []
                val_loss_history = []

    training_epochs_run = int(len(loss_history) or 0)

    return {
        'metrics': {
            'signal': signal,
            'confidence': confidence,
            'directional_accuracy': directional_accuracy,
            'precision': precision,
            'recall': recall,
            'trade_count': trade_count,
            'signal_probability': next_prob,
            'current_close': current_close,
            'price_target': price_target,
            'target_gap': target_gap,
            'target_gap_pct': target_gap_pct,
            'regression_mae': regression_mae,
            'regression_rmse': regression_rmse,
            'confusion_matrix': confusion,
            'training_epochs_run': training_epochs_run,
            'price_source': price_source,
            'model_file': os.path.basename(MODEL_PATH),
            'feature_columns': prepared['feature_columns']
        },
        'historis': historis_list,
        'prediction_history': prediction_history,
        'chart_data': chart_data,
        'loss_history': loss_history,
        'val_loss_history': val_loss_history,
        'reg_loss_history': reg_loss_history,
        'reg_val_loss_history': reg_val_loss_history
    }

# ==========================================
# UNIFIED WEB SERVER ENGINE (PORT 8000)
# ==========================================

class UnifiedServer(BaseHTTPRequestHandler):
    def do_GET(self):
        # 1. Jalur Akses Data JSON API
        if self.path == '/api/data':
            print('[API] /api/data request received', flush=True)
            try:
                payload = generate_api_data()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
                self.send_header('Access-Control-Allow-Headers', '*')
                self.send_header('Connection', 'close')
                self.end_headers()
                
                try:
                    self.wfile.write(json.dumps(payload).encode('utf-8'))
                    print('[API] /api/data response sent', flush=True)
                except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                    pass
                    
            except Exception as e:
                try:
                    self.send_response(500)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
                    self.send_header('Access-Control-Allow-Headers', '*')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    error_response = {"error": str(e)}
                    self.wfile.write(json.dumps(error_response).encode('utf-8'))
                except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                    pass

        # 2. Jalur Akses Tampilan Aplikasi Utama
        elif self.path == '/' or self.path == '/index.html':
            try:
                if os.path.exists(INDEX_PATH):
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    
                    try:
                        with open(INDEX_PATH, 'rb') as file:
                            self.wfile.write(file.read())
                    except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                        pass
                else:
                    self.send_response(404)
                    self.send_header('Content-Type', 'text/plain')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    try:
                        self.wfile.write(b"Error: File index.html tidak ditemukan di folder d:\\btc-predictor")
                    except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                        pass
            except Exception as e:
                try:
                    self.send_response(500)
                    self.send_header('Content-Type', 'text/plain')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.wfile.write(f"Server error: {str(e)}".encode('utf-8'))
                except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                    pass
        
        # 3. Endpoint tidak ditemukan
        else:
            try:
                self.send_response(404)
                self.send_header('Content-Type', 'text/plain')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Connection', 'close')
                self.end_headers()
                try:
                    self.wfile.write(b"404 Not Found")
                except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
                    pass
            except Exception:
                pass

    def do_OPTIONS(self):
        try:
            self.send_response(200)
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
            self.send_header('Access-Control-Allow-Headers', '*')
            self.send_header('Connection', 'close')
            self.end_headers()
        except (ConnectionError, BrokenPipeError, ConnectionAbortedError, OSError):
            pass

    def log_message(self, format, *args):
        return 

def run():
    # Menggunakan ThreadingHTTPServer agar server responsif & tidak diblokir oleh proses AI
    from http.server import ThreadingHTTPServer 
    
    server_address = ('127.0.0.1', 8000)
    
    # Ganti HTTPServer biasa menjadi multi-thread
    httpd = ThreadingHTTPServer(server_address, UnifiedServer)
    
    # Jalankan inisialisasi engine AI di latar belakang agar tidak membekukan server
    try:
        init_thread = threading.Thread(target=initialize_engine_background, daemon=True)
        init_thread.start()
        print('[INIT] Background engine initialization started', flush=True)
    except Exception as e:
        print(f'[INIT] Gagal memulai thread inisialisasi: {e}', flush=True)
        
    print("\n" + "="*60, flush=True)
    print(" SERVER NATIVE MULTI-ENDPOINT AKTIF!", flush=True)
    print(" Buka tautan berikut di browser Anda:", flush=True)
    print(" ➔ http://127.0.0.1:8000/index.html", flush=True)
    print("="*60 + "\n", flush=True)
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVER] Mematikan server...", flush=True)
        httpd.server_close()


if __name__ == '__main__':
    run()
