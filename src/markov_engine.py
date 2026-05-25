import joblib
from collections import defaultdict


def _band(hour: int) -> str:
    """Map hour to time band."""
    try:
        hour = int(hour)
    except (TypeError, ValueError):
        return 'noche'
    if 6 <= hour < 12:
        return 'mañana'
    if 12 <= hour < 20:
        return 'tarde'
    return 'noche'


def train(df) -> dict:
    """
    Train hybrid Markov chains on domain transitions.

    Returns dict with:
    - first_order: first-order transitions {from_domain: {to_domain: count}}
    - first_order_temporal: temporal first-order {band: {from_domain: {to_domain: count}}}
    - second_order: second-order transitions {(domain1, domain2): {domain3: count}}
    """
    df = df.sort_values('datetime')
    domains = df['domain'].tolist()
    hours = df['hour'].tolist()

    first_order = defaultdict(lambda: defaultdict(int))
    first_order_temporal = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    second_order = defaultdict(lambda: defaultdict(int))

    # Build first-order and temporal transitions
    for i in range(len(domains) - 1):
        d_from, d_to = domains[i], domains[i + 1]
        first_order[d_from][d_to] += 1
        first_order_temporal[_band(hours[i])][d_from][d_to] += 1

    # Build second-order transitions
    for i in range(len(domains) - 2):
        second_order[(domains[i], domains[i + 1])][domains[i + 2]] += 1

    return {
        'first_order': {k: dict(v) for k, v in first_order.items()},
        'first_order_temporal': {
            b: {k: dict(v) for k, v in inner.items()}
            for b, inner in first_order_temporal.items()
        },
        'second_order': {k: dict(v) for k, v in second_order.items()},
    }


def predict_next(result: dict, domain: str, hour: int, top_n: int = 3) -> list:
    """
    Predict next domain(s) given current domain and hour.

    Hybrid weighting: 40% global first-order + 60% temporal first-order.
    Returns list of (domain, probability) tuples with normalized probabilities.
    """
    hour = int(hour)
    band = _band(hour)
    candidates = defaultdict(float)

    # Get transitions from current domain
    first = result['first_order'].get(domain, {})
    temporal = result['first_order_temporal'].get(band, {}).get(domain, {})

    # Calculate base counts
    total_f = sum(first.values()) or 1
    total_t = sum(temporal.values()) or 1

    # Combine with hybrid weighting
    for d, c in first.items():
        candidates[d] += 0.4 * (c / total_f)
    for d, c in temporal.items():
        candidates[d] += 0.6 * (c / total_t)

    if not candidates:
        return []

    # Normalize and rank
    ranked = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:top_n]
    slice_total = sum(prob for _, prob in ranked)
    return [(d, prob / slice_total) for d, prob in ranked]


def save(result: dict, path: str) -> None:
    """Save trained model to file."""
    joblib.dump(result, path)


def load(path: str) -> dict:
    """Load trained model from file."""
    return joblib.load(path)
