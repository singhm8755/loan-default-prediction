# 🏦 Loan Default Prediction using PySpark

**Big Data Analytics Project - Module 7153CEM (Coventry University)**

## 📊 Project Overview

Distributed ML solution using Apache Spark to predict loan default risk on **67,463 loan records**.

## 🎯 Key Metrics

- **Dataset**: 67,463 records × 35 features
- **Best Model**: Gradient Boosting (AUC: 0.5060)
- **Accuracy**: 90.49%
- **Features**: 10 numeric features
- **Challenge**: Class imbalance (90% non-default, 10% default)

## 📈 Model Performance

| Model | AUC | Accuracy |
|-------|-----|----------|
| Logistic Regression | 0.5028 | 0.9052 |
| Random Forest | 0.5046 | 0.9052 |
| **Gradient Boosting** | **0.5060** | **0.9049** |

## 🛠️ Tech Stack

- **PySpark 4.0.4** - Distributed ML engine
- **MLlib** - Classification algorithms
- **Python 3** - Implementation
- **Kaggle Dataset** - hemanthsai7/loandefault

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Dataset
```python
import kagglehub
path = kagglehub.dataset_download("hemanthsai7/loandefault")
```

### 3. Run Analysis
```bash
python main.py
```

## 📚 Features Used

**Numeric Features** (10):
- funded_amount, interest_rate, loan_amount, debit_to_income
- open_account, public_record, revolving_balance, total_accounts
- income_to_loan (engineered), funded_to_loan (engineered)

## 💡 Key Insights

1. **Class Imbalance Challenge**: 90:10 split causes high accuracy but low AUC
2. **Model Stability**: All models perform similarly (AUC ~0.50)
3. **Data Cleaning**: Handled missing values with median imputation
4. **Feature Engineering**: Created 2 derived features for better predictions

## 👤 Author

**Manthan Singh Jantwal**  
📧 manthanjantwaluk@gmail.com  
🐙 [GitHub](https://github.com/singhm8755)  
🎓 MSc Data Science, Coventry University

## 📝 License

MIT

---

**Module**: 7153CEM - Big Data Analytics & Data Visualisation  
**Institution**: Coventry University  
**Year**: 2025
