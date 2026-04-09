"""Fine-tuning wrapper for Hugging Face sequence classification models (e.g. bert-base-uncased)."""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from tweet_dataset import TweetDataset

# Parameters
MAX_LEN = 128
BATCH_SIZE = 256
LR = 2e-5


class MidsizeModel():
    def __init__(self, model_name):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)

        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def train(self, train_df, epochs):
        """Fine-tune the model on labelled tweet data.

        Args:
            train_df: DataFrame with columns 'tweet' (str) and 'label' (int).
            epochs: Number of training epochs.
        """
        train_dataset = TweetDataset(tweets=train_df.tweet.to_numpy(), labels=train_df.label.to_numpy(),
                                     tokenizer=self.tokenizer, max_len=MAX_LEN)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        optimizer = AdamW(self.model.parameters(), lr=LR, correct_bias=False)
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

        # Training loop
        self.model.train()
        for epoch in range(epochs):
            print(f'Epoch {epoch + 1}/{epochs}')

            epoch_loss = 0
            for batch in tqdm(train_loader):
                optimizer.zero_grad()
                inputs = {
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device),
                    'labels': batch['labels'].to(self.device),
                }
                outputs = self.model(**inputs)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()

            print(f'Train loss: {epoch_loss / len(train_loader)}')

    def predict(self, val_array):
        """Return predicted class indices for a Series of tweet strings.

        Args:
            val_array: pandas Series of tweet strings.

        Returns:
            List of predicted label indices.
        """
        val_dataset = TweetDataset(tweets=val_array.to_numpy(), tokenizer=self.tokenizer, max_len=MAX_LEN)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

        # Evaluation loop
        self.model.eval()
        val_preds = []

        with torch.no_grad():
            for batch in tqdm(val_loader):
                inputs = {
                    'input_ids': batch['input_ids'].to(self.device),
                    'attention_mask': batch['attention_mask'].to(self.device),
                }
                outputs = self.model(**inputs)
                preds = torch.argmax(outputs.logits, dim=1).flatten()
                val_preds.extend(preds.cpu().numpy())

        return val_preds

    def save(self, path):
        """Save the fine-tuned model and tokenizer to disk.

        Args:
            path: Directory path for model.save_pretrained and tokenizer.save_pretrained.
        """
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
