"""Read the passengers and prepare the columns."""

from pathlib import Path

import pandas as pd

DATA_FILE = Path(__file__).parent.parent / "train.csv"

COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
SAME_TITLE = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def load(path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.Series]:
    """Return the passengers and the answer (1 = survived)."""
    passengers = pd.read_csv(path)
    return passengers.drop(columns="Survived"), passengers["Survived"]


def add_features(passengers: pd.DataFrame) -> pd.DataFrame:
    """Add columns that use only the passenger's own row.

    So this step is safe before the split. A step that learns from many rows,
    such as a median, is not: it must be in the pipeline (see models.py).
    """
    # "Braund, Mr. Owen Harris" gives "Mr". "Master" was the title of young boys.
    title = passengers["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    title = title.replace(SAME_TITLE)
    return passengers.assign(
        Title=title.where(title.isin(COMMON_TITLES), "Other"),
        FamilySize=passengers["SibSp"] + passengers["Parch"] + 1,
    )
