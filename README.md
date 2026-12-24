# Titanic survival prediction

A notebook that explores the [Kaggle Titanic dataset](https://www.kaggle.com/c/titanic) and compares nine scikit-learn models.

## Results

Accuracy on 20 % of the data, which the models did not see during the training:

| Model | Accuracy |
|---|---|
| Random forest | 79.3 % |
| Logistic regression | 78.2 % |
| Decision tree | 76.5 % |
| Naive Bayes | 76.0 % |
| Linear SVC | 76.0 % |
| k-nearest neighbours | 67.6 % |
| SVC | 63.7 % |
| SGD | 46.9 % |
| Perceptron | 45.3 % |

## A mistake, and what it teaches

The first version measured the models on their own training data. The decision tree and the random forest got 96.9 %, because they had learned the answers by heart. On new data, the tree gets 76.5 %. A model must be tested on data that it has never seen.

## Run it

```bash
pip install pandas scikit-learn seaborn matplotlib jupyter
jupyter notebook titanic.ipynb
```
