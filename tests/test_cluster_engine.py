import pytest
from src import cluster_engine


def test_train_returns_required_keys(enriched_df):
    result = cluster_engine.train(enriched_df)
    assert 'dbscan' in result
    assert 'iso_forest' in result
    assert 'routine_labels' in result
    assert 'anomaly_labels' in result


def test_routine_labels_length_matches_rows(enriched_df):
    result = cluster_engine.train(enriched_df)
    assert len(result['routine_labels']) == len(enriched_df)


def test_anomaly_labels_are_binary(enriched_df):
    result = cluster_engine.train(enriched_df)
    unique = set(result['anomaly_labels'])
    assert unique.issubset({-1, 1})


def test_save_and_load(enriched_df, tmp_path):
    result = cluster_engine.train(enriched_df)
    path = str(tmp_path / 'cluster.pkl')
    cluster_engine.save(result, path)
    loaded = cluster_engine.load(path)
    assert 'anomaly_labels' in loaded
