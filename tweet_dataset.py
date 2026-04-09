"""PyTorch Dataset wrapper that tokenizes tweets for transformer model input."""

import torch
from torch.utils.data import Dataset


class TweetDataset(Dataset):
    """Tokenizes a list of tweet strings and optionally attaches integer labels.

    Args:
        tweets: Array-like of raw tweet strings.
        tokenizer: Hugging Face tokenizer instance.
        max_len: Maximum token sequence length (sequences are padded/truncated to this).
        labels: Optional array-like of integer labels. When None, __getitem__ omits 'labels'.
    """

    def __init__(self, tweets, tokenizer, max_len, labels=None):
        self.tweets = tweets
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.labels = labels

    def __len__(self):
        return len(self.tweets)

    def __getitem__(self, item):
        """Return a dict with tweet_text, input_ids, attention_mask and (optionally) labels."""
        tweet = str(self.tweets[item])

        encoding = self.tokenizer.encode_plus(
            tweet,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            pad_to_max_length=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return_dict = {
            'tweet_text': tweet,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
        }

        if self.labels is not None:
            label = self.labels[item]
            return_dict['labels'] = torch.tensor(label, dtype=torch.long)

        return return_dict
