"""GloVe Twitter embedding classifier with configurable downstream classifier."""

import joblib
import re

import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# downloaded embeddings beforehand from   https://nlp.stanford.edu/projects/glove/
def load_glove_embeddings(filepath):
    """Load pre-trained GloVe vectors from a text file into a word→vector dict.

    Args:
        filepath: Path to a GloVe .txt file (e.g. glove.twitter.27B.50d.txt).

    Returns:
        dict mapping word strings to numpy float32 arrays.
    """
    embeddings_index = {}
    with open(filepath, 'r', encoding='utf8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype='float32')
            embeddings_index[word] = coefs
    return embeddings_index


def preprocess_text_glove(text):
    """Normalize a tweet for GloVe embedding lookup (lowercase, strip numbers/punctuation).

    Args:
        text: Raw tweet string.

    Returns:
        Cleaned string.
    """
    text = text.lower()  # Lowercase
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Remove whitespace
    return text


class GloVe():
    def __init__(self, model_name, embedding_dim=50, classification_model='logistic'):
        self.model_name = model_name

        self.embedding_dim = embedding_dim
        glove_filepath = f'glove/glove.twitter.27B.{embedding_dim}d.txt'
        self.embeddings_index = load_glove_embeddings(glove_filepath)

        if classification_model == "MLP":
            self.classification_model = MLPClassifier(random_state=1, hidden_layer_sizes=(1024, 256, 128,), max_iter=50)


        elif classification_model == "SVC":
            self.classification_model = SVC(kernel="rbf", C=0.025, random_state=42)

        elif classification_model == "GPC":
            self.classification_model = GaussianProcessClassifier(1.0 * RBF(1.0), random_state=42)

        elif classification_model == "DTC":
            self.classification_model = DecisionTreeClassifier(max_depth=5, random_state=42)

        elif classification_model == "ADA":
            self.classification_model = AdaBoostClassifier(algorithm="SAMME", random_state=42)


        else:
            self.classification_model = LogisticRegression(C=1e5, max_iter=100)

        self.X_train = None  # save embeddings of full dataset at end

    def text_to_embedding(self, text):
        """Convert a tweet string to a mean-pooled GloVe embedding vector.

        Args:
            text: Preprocessed tweet string.

        Returns:
            numpy float32 array of shape (embedding_dim,). Zero vector if no known words.
        """
        words = text.split()
        valid_words = [word for word in words
                       if word in self.embeddings_index
                       and len(self.embeddings_index[word]) == self.embedding_dim]
        if not valid_words:
            return np.zeros(self.embedding_dim)

        embedding_matrix = np.array([self.embeddings_index[word] for word in valid_words])

        return np.mean(embedding_matrix, axis=0)  # average embeddings across a tweet

    def train(self, train_df):
        """Fit the classifier on mean-pooled GloVe embeddings of the training tweets.

        Args:
            train_df: DataFrame with columns 'tweet' (str) and 'label' (int).
        """
        self.X_train = np.array([self.text_to_embedding(preprocess_text_glove(x)) for x in
                                 train_df.tweet])  # shape: (#tweets, embedding_dim)

        Y_train = train_df.label.to_numpy()

        self.classification_model.fit(self.X_train, Y_train)

    def predict(self, val_array):
        """Return predicted labels for a Series of tweet strings.

        Args:
            val_array: pandas Series of tweet strings.

        Returns:
            numpy array of predicted labels.
        """
        X_val = np.array([self.text_to_embedding(preprocess_text_glove(x)) for x in val_array.tolist()])
        val_preds = self.classification_model.predict(X_val)

        return val_preds

    def save(self, path):
        """Save the fitted classifier to disk.

        Args:
            path: Directory path; model is written to path/model.joblib.
        """
        joblib.dump(self.classification_model, f'{path}/model.joblib')
