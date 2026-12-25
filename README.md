# Who survived the Titanic?

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)

Nine scikit-learn models predict which passengers of the Titanic survived. The project shows how to compare models honestly: against a simple rule, and always on passengers that the model has never seen.

![Share of survivors by sex, class, age and family](docs/survivors.png)

## Results

Accuracy from 10-fold cross-validation, repeated 5 times:

| Model | On new passengers | On the training passengers |
|---|---|---|
| SVC | 83.1 % | 84.1 % |
| Linear SVC | 82.9 % | 83.1 % |
| Logistic regression | 82.6 % | 83.0 % |
| Naive Bayes | 81.1 % | 81.5 % |
| Random forest | 80.8 % | 98.3 % |
| k-nearest neighbours | 80.5 % | 87.3 % |
| **Rule: all women survive** | **78.7 %** | 78.7 % |
| Decision tree | 78.4 % | 98.3 % |
| SGD | 78.1 % | 78.8 % |
| Perceptron | 75.4 % | 75.7 % |
| Rule: everybody dies | 61.6 % | 61.6 % |

- One rule without any learning is right for 79 % of the passengers. The best models add only 4 points.
- The first three models are too close to choose a winner.
- The tree and the forest know the training passengers by heart (98 %), but not the new ones. This is overfitting.

## Run it

```bash
pip install -r requirements.txt
python -m titanic.compare      # the table above
jupyter nbconvert --to notebook --execute --inplace titanic.ipynb
```

The notebook [titanic.ipynb](titanic.ipynb) can be read on GitHub, with its charts.

## Test it

```bash
pip install -r requirements-dev.txt
pytest
```

## How it works

- `titanic/data.py` reads the file. It adds the title ("Mr", "Miss", "Master") and the size of the family.
- `titanic/models.py` puts each model in a **pipeline**: fill the empty cells, scale the numbers, turn words into columns, predict. The median and the scale are learned from the training passengers only, so nothing leaks from the test.
- `titanic/compare.py` runs the **cross-validation**. The first version used one test of 179 passengers, where one passenger is worth 0.6 points: a lucky split could change the order of the models.
- **Scaling** matters most for models that measure distances. In a separate check, with the columns of the first version, the SVC went from 68 % to 82 % only because age and fare were put on the same scale.

## Limits

- The models use their default settings. Nothing was tuned.
- 891 passengers is a small dataset: the accuracy changes by 3 to 6 points from one test part to another.
- There is no submission to Kaggle, so there is no official score.

## Credits

Data: [Kaggle, Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic).

Reworked in December 2026 with the help of Claude. The commits show it.
