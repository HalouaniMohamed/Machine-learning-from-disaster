import pandas as pd
import pytest

from titanic.compare import compare
from titanic.data import add_features, load
from titanic.models import WomenSurvive, build_models, prepare_columns


@pytest.fixture(scope="module")
def passengers():
    X, y = load()
    return add_features(X), y


def test_data_is_complete(passengers):
    X, y = passengers
    assert len(X) == 891
    assert X["Age"].isna().sum() == 177
    assert set(y) == {0, 1}


def test_the_answer_is_not_a_feature(passengers):
    assert "Survived" not in passengers[0].columns


@pytest.mark.parametrize(
    "name, title",
    [
        ("Braund, Mr. Owen Harris", "Mr"),
        ("Sagesser, Mlle. Emma", "Miss"),
        ("Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)", "Other"),
    ],
)
def test_title(name, title):
    row = pd.DataFrame({"Name": [name], "SibSp": [1], "Parch": [2]})
    result = add_features(row).iloc[0]
    assert result["Title"] == title
    assert result["FamilySize"] == 4


def test_preparation_learns_from_the_training_rows_only(passengers):
    X, _ = passengers
    train = X.iloc[:600]
    prepare = prepare_columns().fit(train)
    imputer = prepare.named_transformers_["pipeline-1"].named_steps["simpleimputer"]
    assert imputer.statistics_[0] == train["Age"].median()


@pytest.mark.parametrize("name", build_models())
def test_model_accepts_empty_cells_and_unknown_words(name, passengers):
    X, y = passengers
    stranger = X.iloc[[0]].assign(Age=None, Embarked="Z")
    stranger["Age"] = stranger["Age"].astype(float)
    assert build_models()[name].fit(X, y).predict(stranger)[0] in (0, 1)


def test_women_survive_rule():
    X = pd.DataFrame({"Sex": ["female", "male"]})
    assert WomenSurvive().fit(X, [0, 1]).predict(X).tolist() == [1, 0]


def test_logistic_regression_is_better_than_the_rules(passengers):
    results = compare(*passengers, repeats=1).set_index("Model")["Test accuracy"]
    assert results["Logistic regression"] > results["Rule: women survive"] > results["Rule: everybody dies"]
