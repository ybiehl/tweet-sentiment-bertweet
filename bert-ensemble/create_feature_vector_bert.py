"""Run inference with one fine-tuned BERTweet model and save predicted labels and scores as a CSV feature vector."""

import re
from pathlib import Path

import pandas as pd
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import pipeline
from transformers.pipelines.pt_utils import KeyDataset

BERT_MODEL = 1  # 1 or 2

SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent
# The ensemble requires two separately fine-tuned checkpoints. Place them at:
#   fine-tuned-bertweet-large-1/  and  fine-tuned-bertweet-large-2/
# under the project root, then set BERT_MODEL accordingly.


def bert_preprocessing(tweet):
    """Apply BERTweet token replacements: <url> → HTTPURL and <user> → @USER.

    Source: https://github.com/VinAIResearch/BERTweet/blob/master/TweetNormalizer.py

    Args:
        tweet: Raw tweet string.

    Returns:
        Normalized tweet string.
    """
    tweet = re.sub('<url>', 'HTTPURL', tweet)
    tweet = re.sub('<user>', '@USER', tweet)

    return tweet


def preprocess_test_data():
    """Load and preprocess the test set, saving result to test_data.csv."""
    test_data = []
    with open(ROOT_DIR / 'dataset' / 'test_data.txt', 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(line.rstrip().split(',', 1))

    df = pd.DataFrame(test_data, columns=['Id', 'tweet'])

    df['tweet'] = df['tweet'].apply(bert_preprocessing)

    df.to_csv(SCRIPT_DIR / "test_data.csv", index=False)


preprocess_test_data()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

model_path = ROOT_DIR / f"fine-tuned-bertweet-large-{BERT_MODEL}"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)

dataset = load_dataset('csv', data_files={'test': str(SCRIPT_DIR / 'test_data.csv')}, split='test')

classifier = pipeline("sentiment-analysis",
                      model=model,
                      tokenizer=tokenizer,
                      device=device,
                      torch_dtype=torch.float16,
                      batch_size=32)

results = []
for out in tqdm(classifier(KeyDataset(dataset, "tweet"))):
    results.append(out)

df = pd.DataFrame(results)

mapping = {"LABEL_1": 1, "LABEL_0": -1}

df["label"] = df["label"].map(mapping)

df = df.rename(columns={"label": f"label{BERT_MODEL}", "score": f"score{BERT_MODEL}"})

df.to_csv(SCRIPT_DIR / f"feature_vector_test_bert{BERT_MODEL}.csv", index=False)

print("done")
