# Twitter Sentiment Analysis with BERTweet

Binary sentiment classification on tweets, built for the ETH Zurich Computational Intelligence Lab course (FS2024). The project moves from classical NLP baselines up to a fine-tuned domain-specific transformer, reaching **92.0% validation accuracy** with a BERTweet-large ensemble.

---

## Results

| Model | Training data | Validation accuracy |
|---|---:|---:|
| Bag-of-Words (remove stopwords) | Full dataset | 74.8% |
| Bag-of-Words (TF-IDF) | Full dataset | 78.8% |
| GloVe | Full dataset | 79.3% |
| BERTweet-large | 100k | 90.1% |
| BERTweet-large (run 1) | 2M | 91.3% |
| BERTweet-large (run 2) | 2M | 91.4% |
| **Ensemble (2× BERTweet + parenthesis feature)** | 2M | **92.0%** |

The ensemble outperforms the estimated human baseline of 81% accuracy (measured on a sample of the validation set).

---

## Problem statement

The task is binary sentiment classification: given a tweet, predict positive or negative sentiment. Labels in the original competition dataset were derived automatically from smileys (`:)` → positive, `:(` → negative). User mentions and URLs were replaced with placeholder tokens `<user>` and `<url>` before release.

The full dataset contains roughly 2.5M tweets before deduplication and ~2.2M unique samples after removing duplicates (~15% overlap). All pipelines deduplicate using Python sets before any train/val split.

---

## Approaches

### Classical baselines

- **Bag-of-Words** — count vectors, TF-IDF, and bigrams with Logistic Regression / SVM / MLP classifiers (`bog.py`)
- **GloVe** — mean-pooled Twitter GloVe embeddings (50d / 200d) with the same classifier suite (`glove.py`)
- **bert-base-uncased** — lightweight transformer baseline bridging classical and domain-specific models (`midsize_model.py`)

All three are driven by `main.py` with 5-fold cross-validation via `model_configs.py`.

### BERTweet fine-tuning

[`vinai/bertweet-large`](https://huggingface.co/vinai/bertweet-large) is a RoBERTa-style model pre-trained on a large English tweet corpus. Fine-tuning it requires BERTweet-specific preprocessing: `<url>` → `HTTPURL` and `<user>` → `@USER`.

The fine-tuning script uses Hugging Face `Trainer` with fp16 mixed precision, gradient checkpointing, and automatic checkpoint resumption to handle preemption on GPU clusters.

### Ensemble

The ensemble stacks outputs from two independently fine-tuned BERTweet-large models with a handcrafted feature: **unclosed parenthesis count** (open count minus close count). This single feature alone reaches 65.7% accuracy, as unmatched parentheses are a strong informal sentiment signal on Twitter. A 4-layer MLP meta-classifier is trained on the combined feature vector.

---

## Repository structure

```
├── main.py                        # Baseline experiment driver (k-fold CV)
├── model_configs.py               # Model registry and hyperparameters
├── bog.py                         # Bag-of-Words classifier
├── glove.py                       # GloVe embedding classifier
├── midsize_model.py               # bert-base-uncased fine-tuning wrapper
├── tweet_dataset.py               # PyTorch Dataset for transformer models
├── preprocess_text.py             # Shared tweet preprocessing utilities
├── create_submission.py           # Single-model inference → submission.csv
├── bert_tweet.py                  # BERTweet inference wrapper
├── utils.py                       # Experiment metadata helpers
├── preprocessing_configs.py       # Preprocessing config registry
│
├── bertweet-large/
│   ├── create_bert_dataset.py     # Build deduplicated CSV from raw tweets
│   └── finetune_bertweet.py       # Fine-tune vinai/bertweet-large
│
├── bert-ensemble/
│   ├── create_feature_vector_bert.py  # BERT model inference → feature CSVs
│   ├── parenthesis_counter.py         # Handcrafted parenthesis feature
│   ├── train_ensemble.py              # Train MLP meta-classifier
│   └── ensemble_inference.py          # Final ensemble prediction
│
└── CIL_Tweet_Sentiment.pdf        # Full project report
```

---

## Getting started

### 1. Clone and create environment

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

### 2. Download the dataset

Download from the [ETH CIL Text Classification 2024 competition on Kaggle](https://www.kaggle.com/competitions/ethz-cil-text-classification-2024) and place the files in a folder named exactly `dataset/` at the project root:

```
dataset/
├── train_pos_full.txt
├── train_neg_full.txt
└── test_data.txt
```

If you previously placed the data in a folder with a different name, rename it:

```bash
mv twitter-datasets dataset
```

### 3. (GloVe baselines only) Download GloVe Twitter embeddings

Download `glove.twitter.27B.zip` from the [GloVe project page](https://nlp.stanford.edu/projects/glove/) and place the 50d and 200d files in `glove/`:

```
glove/
├── glove.twitter.27B.50d.txt
└── glove.twitter.27B.200d.txt
```

---

## Running the pipelines

### Baseline experiments

```bash
# Bag-of-Words variants
python main.py -mc Bag-of-words-rm -pc none
python main.py -mc Bag-of-words-tf-idf -pc none
python main.py -mc Bag-of-words-bigrams -pc none

# GloVe variants
python main.py -mc GloVe-50d-Log -pc none
python main.py -mc GloVe-200d-Log -pc none

# Lightweight transformer
python main.py -mc bert-base-uncased -pc none
```

Results are saved to `results/{experiment_name}/`. All available model names are defined in `model_configs.py`.

### BERTweet fine-tuning pipeline

```bash
# 1. Build deduplicated CSV datasets (configure N_samples at top of script)
python bertweet-large/create_bert_dataset.py
# → bert_train.csv, bert_test.csv

# 2. Fine-tune (auto-resumes from latest checkpoint on OOM or preemption)
python bertweet-large/finetune_bertweet.py
# → fine-tuned-bertweet-large/

# 3. Generate submission from the single fine-tuned model
python create_submission.py -mc BERTweet-Large -pc none
# → submission.csv
```

### Ensemble pipeline

The ensemble requires **two separately fine-tuned BERTweet-large checkpoints**. After training, place them at:

```
fine-tuned-bertweet-large-1/
fine-tuned-bertweet-large-2/
```

Then generate features and run inference:

```bash
# 1. Generate BERT feature vectors — run once per model
#    Edit BERT_MODEL=1 at the top of the script, then run; repeat with BERT_MODEL=2
python bert-ensemble/create_feature_vector_bert.py
# → bert-ensemble/feature_vector_test_bert{1,2}.csv

# 2. Generate handcrafted parenthesis feature
python bert-ensemble/parenthesis_counter.py
# → bert-ensemble/feature_vector_test_parenthesis.csv

# 3. Train MLP meta-classifier
#    First re-run steps 1–2 on the training set (uncomment the training branch in
#    create_feature_vector_bert.py) to produce feature_vector_bert{1,2}.csv and
#    feature_vector_parenthesis.csv without the 'test_' prefix.
python bert-ensemble/train_ensemble.py
# → bert-ensemble/ensemble_model.pth, bert-ensemble/standard_scaler.pkl

# 4. Final ensemble prediction
python bert-ensemble/ensemble_inference.py
# → bert-ensemble/submission_final.csv
```

---
