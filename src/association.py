import joblib
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules


def train(df, min_support: float = 0.02, min_confidence: float = 0.5) -> dict:
    """
    Train association rules using FP-Growth algorithm.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'session_id' and 'domain' columns
    min_support : float, default=0.02
        Minimum support threshold for FP-Growth
    min_confidence : float, default=0.5
        Minimum confidence threshold for association rules

    Returns:
    --------
    dict with keys:
        'rules' : pd.DataFrame with association rules
        'frequent_items' : pd.DataFrame with frequent itemsets
    """
    sessions = df.groupby('session_id')['domain'].apply(list)
    all_domains = df['domain'].unique().tolist()

    basket = pd.DataFrame(
        [{d: (d in domains) for d in all_domains} for domains in sessions]
    )

    frequent_items = fpgrowth(basket, min_support=min_support, use_colnames=True)

    if frequent_items.empty or not (frequent_items['itemsets'].apply(len) > 1).any():
        return {'rules': pd.DataFrame(), 'frequent_items': frequent_items}

    rules = association_rules(
        frequent_items, metric='confidence',
        min_threshold=min_confidence,
        num_itemsets=len(basket),
    )
    rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)
    return {'rules': rules, 'frequent_items': frequent_items}


def save(result: dict, path: str) -> None:
    """
    Save association rules result to file.

    Parameters:
    -----------
    result : dict
        Dictionary with 'rules' and 'frequent_items' keys
    path : str
        File path to save to
    """
    joblib.dump(result, path)


def load(path: str) -> dict:
    """
    Load association rules result from file.

    Parameters:
    -----------
    path : str
        File path to load from

    Returns:
    --------
    dict with 'rules' and 'frequent_items' keys
    """
    return joblib.load(path)
