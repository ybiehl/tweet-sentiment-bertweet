"""Central registry mapping experiment names to model classes and hyperparameters."""

from bert_tweet import BertTweetLarge
from bog import BOG
from glove import GloVe
from midsize_model import MidsizeModel

model_configs = {
    'bert-base-uncased': {
        'model': MidsizeModel,
        'init_args': {
            'model_name': 'bert-base-uncased',
        },
        'train_args': {
            'epochs': 3,
        },
        'predict_args': {},
        'save_args': {}
    },

    'Bag-of-words-rm': {
        'model': BOG,
        'init_args': {
            'model_name': 'Bag-of-words',
            'variant': 'remove_stopwords',
            'classification_model': 'logistic',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'Bag-of-words-tf-idf': {
        'model': BOG,
        'init_args': {
            'model_name': 'Bag-of-words',
            'variant': 'tf-idf',
            'classification_model': 'logistic',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'Bag-of-words-bigrams': {
        'model': BOG,
        'init_args': {
            'model_name': 'Bag-of-words',
            'variant': 'bigrams',
            'classification_model': 'logistic',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'GloVe-50d-Log': {
        'model': GloVe,
        'init_args': {
            'model_name': 'GloVe-50d-Logistic',
            'embedding_dim': 50,
            'classification_model': 'logistic',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'GloVe-200d-Log': {
        'model': GloVe,
        'init_args': {
            'model_name': 'GloVe-200d-Logistic',
            'embedding_dim': 200,
            'classification_model': 'logistic',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'GloVe-50d-MLP': {
        'model': GloVe,
        'init_args': {
            'model_name': 'GloVe-50d-MLP',
            'embedding_dim': 50,
            'classification_model': 'MLP',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'GloVe-50d-SVC': {
        'model': GloVe,
        'init_args': {
            'model_name': 'GloVe-50d-SVC',
            'embedding_dim': 50,
            'classification_model': 'SVC',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

    'BERTweet-Large': {
        'model': BertTweetLarge,
        'init_args': {
            'model_name': 'BERTweet-Large',
        },
        'train_args': {
        },
        'predict_args': {},
        'save_args': {}
    },

}
