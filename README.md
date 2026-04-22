# 💳 CreditWise — Loan Approval Prediction

A machine learning project that predicts whether a loan application will be approved based on applicant financial data. The project covers the full ML pipeline: data cleaning, exploratory data analysis, feature engineering, model training, and evaluation.

---

## 📌 Project Overview

This notebook builds and compares multiple classification models to predict loan approval outcomes using features like credit score, income, DTI ratio, employment status, and more.

---

## 📂 Dataset

**File:** `loan approval data.csv`

**Key Features:**
| Feature | Description |
|---|---|
| `Applicant_Income` | Monthly income of the primary applicant |
| `Coapplicant_Income` | Monthly income of the co-applicant |
| `Credit_Score` | Applicant's credit score |
| `DTI_Ratio` | Debt-to-Income ratio |
| `Savings` | Applicant's savings amount |
| `Age` | Age of the applicant |
| `Gender` | Gender of the applicant |
| `Education_Level` | Highest education level attained |
| `Employment_Status` | Employment type |
| `Marital_Status` | Marital status |
| `Loan_Purpose` | Purpose of the loan |
| `Property_Area` | Area type (Urban/Semi-Urban/Rural) |
| `Employer_Category` | Category of employer |
| `Loan_Approved` | **Target** — Whether loan was approved (Yes/No) |

---

## 🔧 Tech Stack

- **Python 3.x**
- **Pandas** — Data manipulation
- **NumPy** — Numerical operations
- **Matplotlib / Seaborn** — Data visualization
- **Scikit-learn** — ML models, preprocessing, evaluation

---

## 🚀 Project Pipeline

### 1. 📥 Data Loading
```python
df = pd.read_csv("loan approval data.csv")
```

### 2. 🧹 Data Cleaning & Missing Value Handling
- Numerical columns → imputed with **mean**
- Categorical columns → imputed with **most frequent (mode)**
- Dropped non-informative column: `Applicant_ID`

### 3. 📊 Exploratory Data Analysis (EDA)
- Class balance check via pie chart
- Distribution plots for `Applicant_Income`, `Coapplicant_Income`, `Credit_Score`
- Box plots comparing features against `Loan_Approved`
- Correlation heatmap of all numeric features

### 4. 🔠 Encoding
- **Label Encoding** → `Education_Level`, `Loan_Approved`
- **One-Hot Encoding** → `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category`

### 5. ⚙️ Feature Engineering
- Added squared features for better model performance:
  - `DTI_Ratio_sq = DTI_Ratio²`
  - `Credit_Score_sq = Credit_Score²`

### 6. 🤖 Model Training & Evaluation

Three models were trained and compared:

| Model | Metric Focus |
|---|---|
| Logistic Regression | Baseline classifier |
| K-Nearest Neighbors (KNN) | Distance-based classifier |
| Naive Bayes (GaussianNB) | Probabilistic classifier |

**Evaluation metrics used:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix

### 7. 🏆 Best Model
> **Naive Bayes** achieved the highest **Precision Score** and was selected as the best-performing model.

---

## 📈 Results Summary

| Model | Key Strength |
|---|---|
| Logistic Regression | Good baseline, interpretable |
| KNN | Moderate performance |
| **Naive Bayes** ✅ | **Best Precision** |

---

## 🗂️ Project Structure

```
CreditWise/
│
├── Credit_wise.ipynb        # Main Jupyter Notebook
├── loan approval data.csv   # Dataset
└── README.md                # Project documentation
```

---

## ▶️ Getting Started

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Run the Notebook
```bash
jupyter notebook Credit_wise.ipynb
```

---

## 📚 Key Learnings

- Handling missing values with `SimpleImputer` for both numerical and categorical data
- Applying appropriate encoding strategies (Label vs. One-Hot)
- Feature engineering to improve model performance
- Comparing multiple classifiers using precision-focused evaluation

---

## 🙌 Acknowledgements

Dataset used for educational purposes. Built as part of a machine learning learning journey.
