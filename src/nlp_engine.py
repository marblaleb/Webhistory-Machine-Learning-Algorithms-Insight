import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


def train(df, n_clusters: int = 6) -> dict:
    """
    Train a TF-IDF + K-Means model on the title_clean column.

    Args:
        df: DataFrame with 'title_clean' column
        n_clusters: Number of clusters for K-Means

    Returns:
        dict with keys: vectorizer, model, topic_labels, labels, n_clusters
    """
    texts = df['title_clean'].fillna('').tolist()
    # Guard against empty vocabulary
    if not any(t.strip() for t in texts):
        raise ValueError("train() requires at least one non-empty document in 'title_clean'.")
    # Guard against n_clusters > n_samples
    n_valid = sum(1 for t in texts if t.strip())
    if n_valid < n_clusters:
        raise ValueError(f"n_clusters={n_clusters} exceeds number of non-empty documents ({n_valid}).")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(X)
    return {
        'vectorizer': vectorizer,
        'model': model,
        'topic_labels': _generate_labels(vectorizer, model),
        'labels': labels,
        'n_clusters': n_clusters,
    }


def _generate_labels(vectorizer, model) -> dict:
    """
    Generate human-readable labels for each cluster based on top TF-IDF terms.

    Args:
        vectorizer: Fitted TfidfVectorizer
        model: Fitted KMeans model

    Returns:
        dict mapping cluster id to label string
    """
    feature_names = vectorizer.get_feature_names_out()
    result = {}
    for i, center in enumerate(model.cluster_centers_):
        top_indices = center.argsort()[-3:][::-1]
        result[i] = ' / '.join(feature_names[j] for j in top_indices)
    return result


def predict(result: dict, texts: list) -> np.ndarray:
    """
    Predict cluster labels for new texts.

    Args:
        result: dict returned from train()
        texts: list of text strings

    Returns:
        numpy array of cluster labels
    """
    texts = [t if isinstance(t, str) else '' for t in texts]
    X = result['vectorizer'].transform(texts)
    return result['model'].predict(X)


def save(result: dict, path: str) -> None:
    """
    Save trained model artifacts to disk.

    Args:
        result: dict returned from train()
        path: file path to save to
    """
    joblib.dump(result, path)


def load(path: str) -> dict:
    """
    Load trained model artifacts from disk.

    Args:
        path: file path to load from

    Returns:
        dict with model artifacts
    """
    return joblib.load(path)
