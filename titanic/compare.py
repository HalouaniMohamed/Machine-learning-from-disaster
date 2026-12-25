"""Compare all models on the same passengers.

python -m titanic.compare
"""

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from .data import add_features, load
from .models import SEED, build_models


def compare(X: pd.DataFrame, y: pd.Series, repeats: int = 5) -> pd.DataFrame:
    """Return the accuracy of each model, from 10-fold cross-validation.

    The passengers are cut into 10 parts. Each part is the test once, and the
    other 9 are the training. We do this `repeats` times with other cuts.
    """
    folds = RepeatedStratifiedKFold(n_splits=10, n_repeats=repeats, random_state=SEED)
    rows = []
    for name, model in build_models().items():
        scores = cross_validate(model, X, y, cv=folds, return_train_score=True, n_jobs=-1)
        rows.append(
            {
                "Model": name,
                "Test accuracy": scores["test_score"].mean(),
                "Spread": scores["test_score"].std(),
                "Training accuracy": scores["train_score"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("Test accuracy", ascending=False, ignore_index=True)


def main() -> None:
    X, y = load()
    results = compare(add_features(X), y)
    percent = "{:.1%}".format
    print(results.to_string(index=False, float_format=percent))


if __name__ == "__main__":
    main()
