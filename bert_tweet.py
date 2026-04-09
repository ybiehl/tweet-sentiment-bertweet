"""Inference wrapper for a locally saved fine-tuned BERTweet-large checkpoint."""

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import pipeline


class BertTweetLarge():
    def __init__(self, model_name):
        self.model_name = model_name

        # Load pre-trained finetuned BERTweet model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained("fine-tuned-bertweet-large")
        self.model = AutoModelForSequenceClassification.from_pretrained(
            "fine-tuned-bertweet-large", num_labels=2)
        self.nlp = pipeline("sentiment-analysis", model=self.model, tokenizer=self.tokenizer)

    def train(self, train_df):
        """No-op: this wrapper is inference-only; training is done in bertweet-large/finetune_bertweet.py."""
        pass

    def predict(self, val_array):
        """Run sentiment inference and return labels in competition format (+1 / -1).

        Args:
            val_array: pandas Series of preprocessed tweet strings.

        Returns:
            List of integers: +1 (negative sentiment) or -1 (positive sentiment),
            matching the Kaggle competition label convention.
        """
        val_preds = []

        for tweet in val_array.tolist():
            result = self.nlp(tweet)

            if result[0]['label'] == 'LABEL_0':  # positive sentiment class
                val_preds.append(-1)  # competition format uses -1 for positive
            else:
                val_preds.append(1)

        return val_preds

    def save(self, path):
        """Save the model and tokenizer to disk.

        Args:
            path: Directory path for model.save_pretrained and tokenizer.save_pretrained.
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
