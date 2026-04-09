"""Build deduplicated train/val CSVs from raw tweet files for BERTweet fine-tuning."""

import re
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent


def bert_preprocessing(tweet):
    """Apply BERTweet-required token replacements to a raw tweet.

    Replaces dataset placeholder tokens with the BERTweet vocabulary equivalents:
    <url> → HTTPURL and <user> → @USER.

    Args:
        tweet: Raw tweet string.

    Returns:
        Normalized tweet string.
    """
    # source https://github.com/VinAIResearch/BERTweet/blob/master/TweetNormalizer.py
    tweet = re.sub('<url>', 'HTTPURL', tweet)
    tweet = re.sub('<user>', '@USER', tweet)

    return tweet


pos_tweets = set()
with open(ROOT_DIR / 'dataset' / 'train_pos_full.txt', 'r', encoding='utf-8') as f:
    for line in f:
        pos_tweets.add(line.rstrip())

neg_tweets = set()
with open(ROOT_DIR / 'dataset' / 'train_neg_full.txt', 'r', encoding='utf-8') as f:
    for line in f:
        neg_tweets.add(line.rstrip())

data = {'tweet': list(pos_tweets) + list(neg_tweets), 'label': [1] * len(pos_tweets) + [0] * len(neg_tweets)}
df = pd.DataFrame(data)
df['tweet'] = df['tweet'].apply(bert_preprocessing)
shuffled_df = df.sample(frac=1).reset_index(drop=True)

N_samples = 2 * 10 ** 6  # 2M train samples used for finetuning
N_samples_test = 10000

shuffled_df.head(N_samples).to_csv(SCRIPT_DIR / "bert_train.csv", index=False)
shuffled_df.tail(N_samples_test).to_csv(SCRIPT_DIR / "bert_test.csv", index=False)  # validation set
