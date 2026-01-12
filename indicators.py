
import pandas as pd
import pandas_ta as ta

def load_and_preprocess_data(csv_path: str) -> pd.DataFrame:
    """
    CSV'den EURUSD verilerini yükler ve teknik göstergeler ekleyerek ön işlemden geçirir.
    Beklenen sütunlar: [Gmt time, Open, High, Low, Close, Volume].
    """
    df = pd.read_csv(csv_path, parse_dates=True, index_col='Gmt time')
    
    # Her ihtimale karşı tarihe göre sırala
    df.sort_index(inplace=True)
    
    # pandas_ta'dan örnek teknik göstergeler
    df['rsi_14'] = ta.rsi(df['Close'], length=14)
    df['ma_20'] = ta.sma(df['Close'], length=20)
    df['ma_50'] = ta.sma(df['Close'], length=50)
    df['atr'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
    
    # Daha fazla özellik ekleyebilirsiniz: eğimler, mum çubuğu formasyonları vb.
    # Örneğin: ma_20 eğimi
    df['ma_20_slope'] = df['ma_20'].diff()
    
    # NaN değerine sahip satırları at
    df.dropna(inplace=True)
    
    return df
