# Loan Default Prediction using PySpark

**Big Data Analytics project (7153CEM, Coventry University)** — a distributed PySpark MLlib pipeline that predicts loan default, and a worked example of why accuracy is a misleading metric on imbalanced data.

> 📁 The code currently lives in the [`loan-default-prediction/`](loan-default-prediction/) subfolder. This root README exists so the project is understandable from the landing page; flattening the folder is on the to-do list.

## Project overview

- **Dataset**: Kaggle `hemanthsai7/loandefault` — **67,463 loan records**, 35 raw features
- **Features used**: 10 numeric features (funded_amount, interest_rate, loan_amount, debit_to_income, open_account, public_record, revolving_balance, total_accounts, plus two engineered ratios: income_to_loan, funded_to_loan)
- **Pipeline**: median imputation for missing values → VectorAssembler → StandardScaler → classifier, all in Spark MLlib
- **Models compared**: Logistic Regression, Random Forest, Gradient Boosting

## Results — read the AUC, not the accuracy

The classes are heavily imbalanced: roughly **90% non-default / 10% default**. A model that predicts "no default" for everyone already scores ~90% accuracy while catching **zero** defaults. That is exactly what the accuracy column below is showing.

| Model | ROC-AUC | Accuracy |
|---|---|---|
| Logistic Regression | 0.5028 | 0.9052 |
| Random Forest | 0.5046 | 0.9052 |
| Gradient Boosting | 0.5060 | 0.9049 |

ROC-AUC around **0.51 is close to chance (0.50)**: with these features and this setup, the models barely rank defaulters above non-defaulters. Earlier profile text quoted an "88% accuracy" headline for this project; that has been removed because accuracy alone misrepresents performance here. The honest summary is: the distributed pipeline works end-to-end, but predictive signal in the chosen features is weak, and the evaluation has to say so.

## What I would do next

- Report **precision, recall, F1 and PR-AUC** for the default class, not just accuracy/ROC-AUC
- Handle imbalance explicitly: class weighting, threshold tuning for the cost of missed defaults, or resampling
- Engineer stronger features (credit-history depth, utilisation trends, payment behaviour) and check for label leakage / target definition issues
- Compare against a simple non-Spark baseline (scikit-learn) to separate "big data tooling" value from modelling value

## How to run

```bash
git clone https://github.com/singhm8755/loan-default-prediction.git
cd loan-default-prediction/loan-default-prediction
pip install -r requirements.txt
```

Download the dataset with KaggleHub (requires a Kaggle account/API token):

```python
import kagglehub

path = kagglehub.dataset_download("hemanthsai7/loandefault")
print("Dataset downloaded to:", path)
```

Then run the pipeline:

```bash
python main.py
```

Requires a local Spark/PySpark setup (developed with PySpark 4.0.4) and Java.

## Tech stack

Python, PySpark, Spark MLlib, KaggleHub

## Author

**Manthan Singh Jantwal** — MSc Data Science, Coventry University
📧 manthanjantwaluk@gmail.com · 💼 [LinkedIn](https://www.linkedin.com/in/manthan-singh-jantwal-4372a6147/) · 🐙 [GitHub](https://github.com/singhm8755)
