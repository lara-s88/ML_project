# 🌸 Machine Learning Project

A Machine Learning project covering **Numerical Regression**, **Image Classification**, and **Text Classification**, deployed in a multi-page **Streamlit** app.

---

## 📁 Project Structure

```text
ML_project/
├── .streamlit/
│   └── config.toml
├── UI/
│   └── ml_dashboard.py
├── data/
│   ├── flowers/
│   ├── insurance.csv
│   ├── spam.csv
│   └── arabic_sms_spam.csv
├── part_a_numerical/
│   ├── medical_cost.ipynb
│   └── medical_cost_model.joblib
├── part_b_image/
│   ├── flower_classification.ipynb
│   └── flower_classifier_bundle.joblib
├── part_c_text/
│   ├── text_classification.ipynb
│   └── text_classification_models.joblib
├── requirements.txt
└── README.md
```

---

## 📊 Models & Results

### Part A: Medical Cost Prediction (Numerical)
- **Dataset:** Medical Insurance Cost (`1,338` rows, `6` features) with 5% synthetic missing values.
- **Preprocessing:** Median/mode imputation, `StandardScaler`, and `OneHotEncoder`.
- **Bonus:** Linear Regression implemented from scratch using NumPy.

| Model | MAE ($) | RMSE ($) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **KNN Regression ($K=7$)** | **4,206.34** | **6,219.54** | **0.73** |
| Linear Regression (Scikit-learn) | 4,719.89 | 6,455.43 | 0.71 |
| Linear Regression (NumPy) | 4,724.19 | 6,451.88 | 0.71 |

---

### Part B: Flower Classification (Image)
- **Dataset:** `4,307` unique flower images across 5 classes (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`) after MD5 deduplication.
- **Features (`160x160`):** HSV & Lab Color Histograms, Spatial Color Moments, LBP, and PCA-reduced HOG (`150` components).
- **Bonus:** 5-fold Stratified Stacking Ensemble (SVC, XGBoost, Random Forest, Logistic Regression, KNN).

| Model | Val Accuracy | Test Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: |
| **Stacking Ensemble** | **80.96%** | **78.52%** | **0.7830** |
| XGBoost | 78.79% | 78.21% | 0.7814 |
| SVC (RBF) | 78.02% | 76.51% | 0.7639 |
| Logistic Regression | 74.46% | 72.33% | 0.7203 |
| KNN ($K=21$, Cosine) | 73.53% | 69.55% | 0.6931 |
| K-Means ($K=40$) | 55.42% | 53.01% | 0.5300 |

---

### Part C: SMS Spam Detection (Text)
- **Dataset:** `5,176` unique SMS messages (`spam.csv`), balanced via training undersampling (plus an additional experiment on `arabic_sms_spam.csv`).
- **Pipeline:** Regex text cleaning, stopword removal, `TfidfVectorizer(max_features=6000)`, Logistic Regression, and Linear SVM.

| Model | Test Accuracy | Ham F1 | Spam Precision | Spam Recall | Spam F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression ($C=5$)** | **97.04%** | **0.98** | 0.85 | **0.94** | **0.89** |
| **Linear SVM ($C=0.1$)** | 96.78% | **0.98** | **0.86** | 0.90 | 0.88 |

---

## 🚀 Setup & Run

```bash
git clone [https://github.com/lara-s88/ML_project.git](https://github.com/lara-s88/ML_project.git)
cd ML_project
pip install -r requirements.txt
streamlit run UI/ml_dashboard.py
```

---

## 👥 Team Members

| # | Name | Student ID | Part |
| :-: | :--- | :---: | :--- |
| 1 | **Lara Sameh Mohamed Ahmed** | `212400695` | Part A — Numerical Data |
| 2 | **Mennatullah Walid Abdelrahman Ali** | `212400816` | Part A — Numerical Data |
| 3 | **Abraam Mamdouh Sadek Ibrahim** | `212400011` | Part B — Image Data |
| 4 | **Mariaam Abdelbaky Mohamed Maher** | `212401307` | Part B — Image Data |
| 5 | **Maryam Sayed Mahmoud Mizar** | `212400778` | Part C — Text Data |
| 6 | **Mayar Ibrahim Mohamed Kamal** | `212400825` | Part C — Text Data |
