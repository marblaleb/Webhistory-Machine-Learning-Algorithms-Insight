import re
import numpy as np
import pandas as pd
from urllib.parse import urlparse

REQUIRED_COLUMNS = [
    'order', 'id', 'date', 'time', 'title',
    'url', 'visitCount', 'typedCount', 'transition'
]

_STOPWORDS = {
    'the','a','an','and','or','but','in','on','at','to','for','of','with','by',
    'de','la','el','en','y','los','las','un','una','es','que','se','no','lo',
    'le','su','al','del','por','con','como','si','ya','mi','me','te','tu',
}

def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {missing}")
    return df.copy()

def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['datetime'] = pd.to_datetime(
        df['date'] + ' ' + df['time'], format='%m/%d/%Y %H:%M:%S', errors='coerce'
    )
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['week'] = df['datetime'].dt.isocalendar().week.astype('Int64')
    df['month'] = df['datetime'].dt.month
    df['year'] = df['datetime'].dt.year
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['domain'] = df['url'].apply(lambda u: urlparse(str(u)).netloc)
    df['domain'] = df['domain'].replace('', 'unknown')
    df['title_clean'] = df['title'].apply(_clean_title)
    df = _build_sessions(df)
    return df

def _clean_title(text) -> str:
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = re.sub(r'[^a-záéíóúüñ\s]', ' ', text)
    return ' '.join(w for w in text.split() if w not in _STOPWORDS and len(w) > 2)

def _build_sessions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values('datetime').copy()
    gap = pd.Timedelta(minutes=15)
    session_id, sessions, prev = 0, [], None
    for dt in df['datetime']:
        if pd.isna(dt):
            sessions.append(session_id)
            continue
        if prev is None or (dt - prev) > gap:
            session_id += 1
        sessions.append(session_id)
        prev = dt
    df['session_id'] = sessions
    return df
