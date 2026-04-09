"""Run final ensemble inference: load feature vectors, apply trained MLP, write submission CSV."""

from pathlib import Path

import joblib
import pandas as pd
import torch
import torch.nn as nn


def get_label(file_path):
    """Read the label column from a CSV file, skipping the header row.

    Args:
        file_path: Path to a CSV where the last comma-separated value on each line is the label.

    Returns:
        List of label strings (header excluded).
    """
    labels = []
    # Open the file in read mode
    with open(file_path, 'r') as file:
        # Iterate over each line in the file
        for line in file:
            # Remove any trailing newline characters or whitespace
            line = line.strip()

            if ',' in line:
                # Take the substring after the last comma
                label = line.split(',')[-1]
                labels.append(label)

            else:
                # If no comma is found, handle accordingly (e.g., print the whole line or an empty string)
                print("no comma found in line:", line)

    labels = labels[1:]  # remove header
    return labels


SCRIPT_DIR = Path(__file__).parent
ROOT_DIR = SCRIPT_DIR.parent

# Load the data
features_bert1 = pd.read_csv(SCRIPT_DIR / 'feature_vector_test_bert1.csv', dtype=float)
features_bert2 = pd.read_csv(SCRIPT_DIR / 'feature_vector_test_bert2.csv', dtype=float)
features_parenthesis = pd.read_csv(SCRIPT_DIR / 'feature_vector_test_parenthesis.csv', dtype=float)

data = pd.concat([features_bert1, features_bert2, features_parenthesis], axis=1)

X = data.iloc[:, :].values
X_test = X

# Standardize the features
scaler = joblib.load(SCRIPT_DIR / 'standard_scaler.pkl')

X_test = scaler.transform(X_test)
X_test = torch.tensor(X_test, dtype=torch.float32)


class MLP(nn.Module):
    """4-layer MLP meta-classifier — must match the architecture in train_ensemble.py."""

    def __init__(self, input_size):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 32)
        self.fc4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.sigmoid(self.fc4(x))
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device:", device)

model = MLP(input_size=X_test.shape[1]).to(device)

# Load the saved state dictionary
model.load_state_dict(torch.load(SCRIPT_DIR / 'ensemble_model.pth', weights_only=True))

outputs = model(X_test)

prediction = (outputs > 0.5).float()

test_data = []
with open(ROOT_DIR / 'dataset' / 'test_data.txt', 'r', encoding='utf-8') as f:
    for line in f:
        test_data.append(line.rstrip().split(',', 1))

df = pd.DataFrame(test_data, columns=['Id', 'tweet'])

submission_df = df[['Id']].copy()
submission_df['Prediction'] = prediction

mapping = {1: 1, 0: -1}  # map 0 to -1 for kaggle
submission_df["Prediction"] = submission_df["Prediction"].map(mapping)

submission_df.to_csv(SCRIPT_DIR / 'submission_final.csv', index=False)
