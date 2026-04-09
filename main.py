"""Baseline experiment runner: 5-fold cross-validation over BOG, GloVe, and transformer models."""

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold

import preprocess_text
from model_configs import model_configs
from preprocessing_configs import preprocessing_configs
from utils import class_to_str

# Parameters
KFOLDS = 5
RANDOM_SEED = 3141592

if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('-mc', '--model_config', type=str, required=True, help='The model configuration name')
    parser.add_argument('-pc', '--prep_config', type=str, required=True, help='The preprocessing configuration name')
    args = parser.parse_args()

    # Load the configs
    model_config = model_configs[args.model_config]
    preprocessing_config = preprocessing_configs[args.prep_config]
    experiment_name = f'{args.model_config}___{args.prep_config}'
    experiment_path = f'results/{experiment_name}'

    # Check if the experiment results already exist
    if os.path.isdir(experiment_path):
        print(
            f"Results for experiment {experiment_name} already exist. Delete the corresponding results folder first before running the experiment again.")
        quit()

    # Load the dataset
    pos_tweets = set()
    with open('dataset/train_pos_full.txt', 'r', encoding='utf-8') as f:
        for line in f:
            pos_tweets.add(line.rstrip())

    neg_tweets = set()
    with open('dataset/train_neg_full.txt', 'r', encoding='utf-8') as f:
        for line in f:
            neg_tweets.add(line.rstrip())

    data = {'tweet': list(pos_tweets) + list(neg_tweets), 'label': [1] * len(pos_tweets) + [0] * len(neg_tweets)}
    df = pd.DataFrame(data)

    # Shuffling with pandas, because KFold shuffling doesn't seem to work well
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Preprocess the dataset
    df['tweet'] = df['tweet'].apply(preprocess_text.preprocess_tweet)

    # k-fold cross-validation
    kf = KFold(n_splits=KFOLDS, shuffle=True, random_state=RANDOM_SEED)

    results = {'accuracy': [], 'f1': []}
    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f'Fold {fold + 1}')

        # Initalize the model
        model = model_config['model'](**model_config['init_args'])

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        # Train the model
        model.train(train_df, **model_config['train_args'])

        # Get the predictions on the validation set
        val_preds = model.predict(val_df.tweet, **model_config['predict_args'])

        accuracy = accuracy_score(val_df.label, val_preds)
        f1 = f1_score(val_df.label, val_preds)
        results['accuracy'].append(accuracy)
        results['f1'].append(f1)

        print(f"Validation accuracy: {accuracy}")
        print(f"Validation F1 score: {f1}")

        del model

    # Summary of results
    results['avg_accuracy'] = np.mean(results['accuracy'])
    results['avg_f1'] = np.mean(results['f1'])
    print(f"Average accuracy: {results['avg_accuracy']}")
    print(f"Average F1 score: {results['avg_f1']}")

    # Final model training over all data
    model = model_config['model'](**model_config['init_args'])
    model.train(df, **model_config['train_args'])

    # Saving the results, configs and model checkpoint
    os.mkdir(experiment_path)
    with open(f'{experiment_path}/results.json', 'w') as f:
        json.dump(results, f)
    with open(f'{experiment_path}/model_config.json', 'w') as f:
        json.dump(model_config, f, default=class_to_str)
    with open(f'{experiment_path}/preprocessing_config.json', 'w') as f:
        json.dump(preprocessing_config, f, default=class_to_str)

    model.save(experiment_path, **model_config['save_args'])
