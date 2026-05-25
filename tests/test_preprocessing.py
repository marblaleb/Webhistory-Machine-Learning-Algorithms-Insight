import pytest
import numpy as np
from src.preprocessing import validate, enrich, _clean_title

REQUIRED_COLS = ['order','id','date','time','title','url','visitCount','typedCount','transition']

def test_validate_passes_with_correct_columns(sample_df):
    result = validate(sample_df)
    assert list(result.columns) == list(sample_df.columns)

def test_validate_raises_on_missing_column(sample_df):
    bad_df = sample_df.drop(columns=['visitCount'])
    with pytest.raises(ValueError, match="visitCount"):
        validate(bad_df)

def test_enrich_adds_datetime_column(enriched_df):
    assert 'datetime' in enriched_df.columns
    assert enriched_df['datetime'].notna().all()

def test_enrich_adds_circular_features(enriched_df):
    assert 'hour_sin' in enriched_df.columns
    assert 'hour_cos' in enriched_df.columns
    assert enriched_df['hour_sin'].between(-1, 1).all()
    assert enriched_df['hour_cos'].between(-1, 1).all()

def test_enrich_extracts_domain(enriched_df):
    assert 'domain' in enriched_df.columns
    assert 'github.com' in enriched_df['domain'].values
    assert 'youtube.com' in enriched_df['domain'].values

def test_enrich_adds_session_id(enriched_df):
    assert 'session_id' in enriched_df.columns
    assert enriched_df['session_id'].nunique() > 1

def test_clean_title_removes_stopwords():
    result = _clean_title("The GitHub Pull Requests Page")
    assert 'the' not in result
    assert 'github' in result

def test_clean_title_handles_nan():
    assert _clean_title(None) == ''
    assert _clean_title(float('nan')) == ''
