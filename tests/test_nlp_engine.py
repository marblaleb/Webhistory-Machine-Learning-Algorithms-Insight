import pytest
from src import nlp_engine


def test_train_returns_required_keys(enriched_df):
    result = nlp_engine.train(enriched_df, n_clusters=3)
    assert 'vectorizer' in result
    assert 'model' in result
    assert 'topic_labels' in result
    assert 'labels' in result
    assert 'n_clusters' in result


def test_train_labels_count_matches_rows(enriched_df):
    result = nlp_engine.train(enriched_df, n_clusters=3)
    assert len(result['labels']) == len(enriched_df)


def test_train_topic_labels_are_strings(enriched_df):
    result = nlp_engine.train(enriched_df, n_clusters=3)
    for label in result['topic_labels'].values():
        assert isinstance(label, str)
        assert len(label) > 0


def test_predict_returns_array_same_length(enriched_df):
    result = nlp_engine.train(enriched_df, n_clusters=3)
    texts = enriched_df['title_clean'].tolist()
    preds = nlp_engine.predict(result, texts)
    assert len(preds) == len(texts)
    assert set(preds).issubset(set(range(result['n_clusters'])))


def test_save_and_load(enriched_df, tmp_path):
    result = nlp_engine.train(enriched_df, n_clusters=3)
    path = str(tmp_path / 'nlp.pkl')
    nlp_engine.save(result, path)
    loaded = nlp_engine.load(path)
    assert loaded['n_clusters'] == 3
    preds = nlp_engine.predict(loaded, enriched_df['title_clean'].tolist())
    assert len(preds) == len(enriched_df)
