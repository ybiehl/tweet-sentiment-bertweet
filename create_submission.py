"""Generate a competition submission CSV from a trained model and the test set."""

import argparse

import pandas as pd

import preprocess_text
from model_configs import model_configs
from preprocessing_configs import preprocessing_configs

if __name__ == "__main__":
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('-mc', '--model_config', type=str, required=True, help='The model configuration name')
    parser.add_argument('-pc', '--prep_config', type=str, required=True, help='The preprocessing configuration name')
    args = parser.parse_args()

    # Load the configs
    model_config = model_configs[args.model_config]
    preprocessing_config = preprocessing_configs[args.prep_config]

    test_data = []
    with open('dataset/test_data.txt', 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(line.rstrip().split(',', 1))

    df = pd.DataFrame(test_data, columns=['Id', 'tweet'])

    df['tweet'] = df['tweet'].apply(preprocess_text.preprocess_tweet)

    model = model_config['model'](**model_config['init_args'])
    test_preds = model.predict(df.tweet, **model_config['predict_args'])

    submission_df = df[['Id']].copy()
    submission_df['Prediction'] = test_preds
    submission_df.to_csv('submission.csv', index=False)
