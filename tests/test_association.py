import pytest
import pandas as pd
from src import association


def test_train_returns_required_keys(enriched_df):
    result = association.train(enriched_df, min_support=0.01, min_confidence=0.1)
    assert 'rules' in result
    assert 'frequent_items' in result


def test_rules_is_dataframe(enriched_df):
    result = association.train(enriched_df, min_support=0.01, min_confidence=0.1)
    assert isinstance(result['rules'], pd.DataFrame)


def test_rules_have_expected_columns(enriched_df):
    result = association.train(enriched_df, min_support=0.01, min_confidence=0.1)
    if not result['rules'].empty:
        for col in ['antecedents', 'consequents', 'support', 'confidence', 'lift']:
            assert col in result['rules'].columns


def test_save_and_load(enriched_df, tmp_path):
    result = association.train(enriched_df, min_support=0.01, min_confidence=0.1)
    path = str(tmp_path / 'association.pkl')
    association.save(result, path)
    loaded = association.load(path)
    assert 'rules' in loaded
