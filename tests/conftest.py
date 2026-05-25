import pandas as pd
import pytest

@pytest.fixture
def sample_df():
    data = {
        'order': range(1, 21),
        'id': range(101, 121),
        'date': ['5/1/2025'] * 10 + ['5/2/2025'] * 10,
        'time': [
            '09:00:00', '09:05:00', '09:30:00', '09:35:00', '14:00:00',
            '14:10:00', '14:30:00', '22:00:00', '22:10:00', '22:20:00',
            '09:00:00', '09:05:00', '09:30:00', '09:35:00', '14:00:00',
            '14:10:00', '14:30:00', '22:00:00', '22:10:00', '22:20:00',
        ],
        'title': [
            'GitHub Homepage', 'GitHub Pull Requests', 'Stack Overflow Question',
            'Stack Overflow Answer', 'YouTube Homepage', 'YouTube Video Tutorial',
            'Reddit Homepage', 'Netflix Movie', 'Netflix Series', 'Netflix Catalog',
            'GitHub Issues', 'GitHub Code Review', 'Stack Overflow Debug',
            'Stack Overflow Python', 'YouTube Learning', 'YouTube Programming',
            'Reddit Programming', 'Netflix Show', 'Netflix Documentary', 'Netflix Film',
        ],
        'url': [
            'https://github.com', 'https://github.com/pulls',
            'https://stackoverflow.com/q/1', 'https://stackoverflow.com/a/1',
            'https://youtube.com', 'https://youtube.com/watch?v=1',
            'https://reddit.com', 'https://netflix.com',
            'https://netflix.com/watch/1', 'https://netflix.com/browse',
            'https://github.com/issues', 'https://github.com/review',
            'https://stackoverflow.com/q/2', 'https://stackoverflow.com/q/3',
            'https://youtube.com/watch?v=2', 'https://youtube.com/watch?v=3',
            'https://reddit.com/r/programming', 'https://netflix.com/watch/2',
            'https://netflix.com/watch/3', 'https://netflix.com/watch/4',
        ],
        'visitCount': [5,3,2,2,10,8,4,6,5,4,3,2,2,2,6,5,3,5,4,3],
        'typedCount': [2,0,1,0,1,0,1,1,0,0,1,0,0,0,0,0,1,1,0,0],
        'transition': [
            'typed','link','typed','link','typed','link','typed',
            'typed','link','link','typed','link','link','link',
            'typed','link','typed','typed','link','link',
        ],
    }
    return pd.DataFrame(data)

@pytest.fixture
def enriched_df(sample_df):
    from src.preprocessing import validate, enrich
    return enrich(validate(sample_df))
