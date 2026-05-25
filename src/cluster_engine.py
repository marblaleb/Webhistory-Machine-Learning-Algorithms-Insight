import joblib
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def train(df) -> dict:
    """
    Train clustering and anomaly detection models.

    Uses DBSCAN to identify temporal routine clusters based on circular
    time features (hour_sin, hour_cos) and day of week.

    Uses Isolation Forest to detect anomalous browsing patterns based on
    hour, visit count, and day of week.

    Args:
        df: DataFrame with columns hour_sin, hour_cos, day_of_week, hour, visitCount

    Returns:
        dict with keys:
            - dbscan: trained DBSCAN model
            - iso_forest: trained IsolationForest model
            - scaler: fitted StandardScaler for inference
            - routine_labels: cluster assignments (-1 = noise, 0+ = cluster ID)
            - anomaly_labels: anomaly flags (-1 = anomaly, 1 = normal)
    """
    # Input validation
    required = ['hour_sin', 'hour_cos', 'day_of_week', 'hour', 'visitCount']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"train() missing required columns: {missing}")
    if len(df) == 0:
        raise ValueError("train() requires a non-empty DataFrame.")

    # DBSCAN for routine detection
    features_routine = df[['hour_sin', 'hour_cos', 'day_of_week']].values
    dbscan = DBSCAN(eps=0.3, min_samples=3)
    routine_labels = dbscan.fit_predict(features_routine)

    # Isolation Forest for anomaly detection
    scaler = StandardScaler()
    features_anomaly = scaler.fit_transform(
        df[['hour', 'visitCount', 'day_of_week']].values
    )
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    anomaly_labels = iso_forest.fit_predict(features_anomaly)

    return {
        'dbscan': dbscan,
        'iso_forest': iso_forest,
        'scaler': scaler,
        'routine_labels': routine_labels,
        'anomaly_labels': anomaly_labels,
    }


def save(result: dict, path: str) -> None:
    """
    Serialize clustering results to disk.

    Args:
        result: dict from train()
        path: file path to write pickle file
    """
    joblib.dump(result, path)


def load(path: str) -> dict:
    """
    Load serialized clustering results from disk.

    Args:
        path: file path to read pickle file

    Returns:
        dict with dbscan, iso_forest, scaler, routine_labels, anomaly_labels
    """
    return joblib.load(path)
