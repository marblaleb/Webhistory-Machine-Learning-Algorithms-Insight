import pytest
from src import markov_engine


def test_train_returns_required_keys(enriched_df):
    result = markov_engine.train(enriched_df)
    assert 'first_order' in result
    assert 'first_order_temporal' in result
    assert 'second_order' in result


def test_first_order_contains_known_transition(enriched_df):
    result = markov_engine.train(enriched_df)
    assert 'github.com' in result['first_order']


def test_predict_next_returns_list(enriched_df):
    result = markov_engine.train(enriched_df)
    preds = markov_engine.predict_next(result, 'github.com', hour=9)
    assert isinstance(preds, list)


def test_predict_next_probabilities_sum_to_one(enriched_df):
    result = markov_engine.train(enriched_df)
    preds = markov_engine.predict_next(result, 'github.com', hour=9)
    if preds:
        total = sum(p for _, p in preds)
        assert abs(total - 1.0) < 1e-6


def test_predict_next_unknown_domain_returns_empty(enriched_df):
    result = markov_engine.train(enriched_df)
    preds = markov_engine.predict_next(result, 'unknown-domain-xyz.com', hour=9)
    assert preds == []


def test_save_and_load(enriched_df, tmp_path):
    result = markov_engine.train(enriched_df)
    path = str(tmp_path / 'markov.pkl')
    markov_engine.save(result, path)
    loaded = markov_engine.load(path)
    assert 'first_order' in loaded
