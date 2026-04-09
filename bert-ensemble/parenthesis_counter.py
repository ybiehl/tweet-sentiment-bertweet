"""Extract unclosed-parenthesis count as a handcrafted sentiment feature for the ensemble."""

from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent

test_data = []
with open(ROOT_DIR / 'dataset' / 'test_data.txt', 'r', encoding='utf-8') as f:
    for line in f:
        test_data.append(line.rstrip().split(',', 1))

df = pd.DataFrame(test_data, columns=['Id', 'tweet'])


def count_unclosed_parentheses(text):
    """Return the net count of unclosed parentheses (open minus close).

    Positive values indicate more opening parens; negative values indicate more closing parens.
    This feature correlates with sentiment: unmatched ')' is associated with positive tweets
    (e.g. ':)') and unmatched '(' with negative tweets (e.g. ':(').

    Args:
        text: Tweet string.

    Returns:
        Integer net parenthesis count.
    """
    open_parens = text.count('(')
    close_parens = text.count(')')
    return open_parens - close_parens


df['unclosed_parentheses'] = df['tweet'].apply(count_unclosed_parentheses)

selected_columns = df[['unclosed_parentheses']]
selected_columns.to_csv(SCRIPT_DIR / 'feature_vector_test_parenthesis.csv', index=False)
