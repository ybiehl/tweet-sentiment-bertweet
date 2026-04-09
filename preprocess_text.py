"""Shared tweet preprocessing utilities used across all pipelines."""

import re


def preprocess_tweet(tweet):
    """Normalize a tweet for BERTweet input.

    Lowercases the text and replaces dataset placeholder tokens with the
    BERTweet vocabulary equivalents: <url> → HTTPURL, <user> → @USER.

    Args:
        tweet: Raw tweet string from the dataset.

    Returns:
        Cleaned tweet string.
    """
    tweet = tweet.lower()
    tweet = re.sub('<url>', 'HTTPURL', tweet)
    tweet = re.sub('<user>', '@USER', tweet)
    return tweet
