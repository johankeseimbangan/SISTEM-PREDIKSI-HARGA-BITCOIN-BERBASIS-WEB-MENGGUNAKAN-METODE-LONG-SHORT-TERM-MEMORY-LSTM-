import numpy as np
from sklearn.preprocessing import MinMaxScaler


def compute_technical_indicators(df):
    data = df.copy()
    data['MA'] = data['Close'].rolling(window=14).mean()
    data['EMA14'] = data['Close'].ewm(span=14, adjust=False).mean()
    data['EMA20'] = data['Close'].ewm(span=20, adjust=False).mean()

    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-9)
    data['RSI'] = 100 - (100 / (1 + rs))

    ema12 = data['Close'].ewm(span=12, adjust=False).mean()
    ema26 = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = ema12 - ema26
    data['MACD_signal'] = data['MACD'].ewm(span=9, adjust=False).mean()

    high_low = data['High'] - data['Low']
    high_close = (data['High'] - data['Close'].shift(1)).abs()
    low_close = (data['Low'] - data['Close'].shift(1)).abs()
    tr = np.maximum(np.maximum(high_low, high_close), low_close)
    data['ATR'] = tr.rolling(window=14).mean()

    high14 = data['High'].rolling(window=14).max()
    low14 = data['Low'].rolling(window=14).min()
    data['WR'] = (high14 - data['Close']) / ((high14 - low14) + 1e-9) * -100

    data['pct_change'] = data['Close'].pct_change()
    data['vol_change'] = data['Volume'].pct_change()

    return data.dropna()


def extract_features(df):
    """
    Menambahkan fitur Log Return ke dataframe yang sudah memiliki technical indicators.
    Returns dataframe dengan kolom baru 'LogReturn', 'NextLogReturn', dan 'NextClose'.
    """
    data = df.copy()
    data['LogReturn'] = np.log(data['Close'] / data['Close'].shift(1))
    data['NextLogReturn'] = data['LogReturn'].shift(-1)
    data['NextClose'] = data['Close'].shift(-1)
    return data.dropna()


def scale_features(data, feature_columns, fit_scaler=True, scaler=None):
    """
    Menskalakan fitur menggunakan MinMaxScaler ke range [0, 1].
    
    Parameters:
    -----------
    data : pd.DataFrame
        Dataframe yang berisi kolom-kolom fitur.
    feature_columns : list
        List nama kolom fitur yang akan diskalakan.
    fit_scaler : bool
        Jika True, fit scaler pada data. Jika False, gunakan scaler yang sudah ada.
    scaler : MinMaxScaler atau None
        Scaler yang sudah di-fit. Digunakan jika fit_scaler=False.
    
    Returns:
    --------
    scaled_data : np.ndarray
        Array hasil scaling dengan shape (n_samples, n_features).
    scaler : MinMaxScaler
        Scaler object untuk inverse transform nantinya.
    """
    if fit_scaler:
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data[feature_columns].values)
    else:
        if scaler is None:
            raise ValueError("Jika fit_scaler=False, scaler harus disediakan.")
        scaled_data = scaler.transform(data[feature_columns].values)
    
    return scaled_data, scaler


def scale_target(data, target_column, fit_scaler=True, scaler=None):
    """
    Menskalakan target (NextLogReturn) menggunakan MinMaxScaler ke range [0, 1].
    
    Parameters:
    -----------
    data : pd.DataFrame
        Dataframe yang berisi kolom target.
    target_column : str
        Nama kolom target.
    fit_scaler : bool
        Jika True, fit scaler pada data. Jika False, gunakan scaler yang sudah ada.
    scaler : MinMaxScaler atau None
        Scaler yang sudah di-fit.
    
    Returns:
    --------
    scaled_target : np.ndarray
        Array hasil scaling dengan shape (n_samples,).
    scaler : MinMaxScaler
        Scaler object.
    """
    if fit_scaler:
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_target = scaler.fit_transform(data[[target_column]].values).flatten()
    else:
        if scaler is None:
            raise ValueError("Jika fit_scaler=False, scaler harus disediakan.")
        scaled_target = scaler.transform(data[[target_column]].values).flatten()
    
    return scaled_target, scaler


def create_dataset(dataset, time_step=60):
    X, y = [], []
    for i in range(len(dataset) - time_step - 1):
        X.append(dataset[i:(i + time_step)])
        y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(y)
