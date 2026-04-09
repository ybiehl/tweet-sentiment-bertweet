"""Bag-of-Words sentiment classifier with configurable vectorizer and downstream classifier."""

import joblib
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


class BOG():
    """
        Trains a Bag-of-word classification model with different Vectorizers and Classifier model
        """

    def __init__(self, model_name, variant, classification_model='logistic'):
        self.model_name = model_name

        if variant == "remove_stopwords":
            self.vectorizer = CountVectorizer(max_features=5000, stop_words='english')

        elif variant == "tf-idf":
            self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')

        elif variant == "bigrams":
            self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english',
                                              ngram_range=(2, 2))

        else:  # variant == "default"
            self.vectorizer = CountVectorizer(max_features=5000)

        if classification_model == "MLP":
            self.classification_model = MLPClassifier(random_state=1, hidden_layer_sizes=(1024, 256, 128,), max_iter=10)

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

    def train(self, train_df):
        """Fit the vectorizer and classifier on the training data.

        Args:
            train_df: DataFrame with columns 'tweet' (str) and 'label' (int).
        """
        X_train = self.vectorizer.fit_transform(train_df.tweet.to_numpy())
        Y_train = train_df.label.to_numpy()

        self.classification_model.fit(X_train, Y_train)

    def predict(self, val_array):
        """Return predicted labels for a Series of tweet strings.

        Args:
            val_array: pandas Series of tweet strings.

        Returns:
            numpy array of predicted labels.
        """
        X_val = self.vectorizer.transform(val_array.to_numpy())
        val_preds = self.classification_model.predict(X_val)

        return val_preds

    def save(self, path):
        """Save the fitted vectorizer and classifier to disk.

        Args:
            path: Directory path; model is written to path/model.joblib.
        """
        joblib.dump({'vectorizer': self.vectorizer, 'classifier': self.classification_model},
                    f'{path}/model.joblib')
