"""The models. Each one is a pipeline: prepare the columns, then predict."""

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Perceptron, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

NUMBERS = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
CATEGORIES = ["Pclass", "Sex", "Embarked", "Title"]
SEED = 2


class WomenSurvive(ClassifierMixin, BaseEstimator):
    """One rule, no learning: all women survive and all men die.

    A model is useful only if it is better than this rule.
    """

    def fit(self, X: pd.DataFrame, y):
        self.classes_ = [0, 1]
        return self

    def predict(self, X: pd.DataFrame):
        return (X["Sex"] == "female").astype(int).to_numpy()


def prepare_columns():
    """Fill the empty cells, put numbers on one scale, turn words into 0/1 columns.

    The median, the scale and the list of words are learned from the training
    rows only, because this step is inside the pipeline.
    """
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        (
            make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
            CATEGORIES,
        ),
        sparse_threshold=0,
    )


def build_models() -> dict[str, BaseEstimator]:
    classifiers = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "SVC": SVC(),
        "Linear SVC": LinearSVC(),
        "k-nearest neighbours": KNeighborsClassifier(n_neighbors=3),
        "Decision tree": DecisionTreeClassifier(random_state=SEED),
        "Random forest": RandomForestClassifier(random_state=SEED),
        "Naive Bayes": GaussianNB(),
        "Perceptron": Perceptron(random_state=SEED),
        "SGD": SGDClassifier(random_state=SEED),
    }
    models = {
        "Rule: everybody dies": DummyClassifier(strategy="most_frequent"),
        "Rule: women survive": WomenSurvive(),
    }
    for name, classifier in classifiers.items():
        models[name] = Pipeline([("prepare", prepare_columns()), ("classify", classifier)])
    return models
