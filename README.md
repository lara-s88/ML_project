# 🌸 Classical Machine Learning Suite & Interactive Dashboard

An end-to-end Classical Machine Learning portfolio project integrating **Tabular Regression**, **Computer Vision Classification**, and **Natural Language Processing (NLP)** into a unified, multi-page **Streamlit** web application.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Repository Structure](#-repository-structure)
- [Models & Performance Summary](#-models--performance-summary)
  - [Part A: Medical Insurance Cost Prediction (Numerical)](#part-a-medical-insurance-cost-prediction-numerical)
  - [Part B: Flower Species Classification (Image)](#part-b-flower-species-classification-image)
  - [Part C: SMS Spam Detection (Text)](#part-c-sms-spam-detection-text)
- [Installation & Setup](#-installation--setup)
- [Running the Streamlit Dashboard](#-running-the-streamlit-dashboard)
- [Team Members & Contributions](#-team-members--contributions)

---

## 🎯 Project Overview

This repository demonstrates practical classical machine learning workflows across three distinct data modalities without relying on deep neural networks:

1. **Numerical Data (`part_a_numerical`):** Predicting annual medical insurance charges using Scikit-learn preprocessing pipelines, KNN Regression, and a from-scratch NumPy Gradient Descent implementation.
2. **Image Data (`part_b_image`):** Classifying 5 flower species using handcrafted multi-modal visual descriptors (HSV/Lab Color Histograms, Spatial Color Moments, Multi-scale LBP, and PCA-reduced HOG) combined in a 5-model Stacking Ensemble.
3. **Text Data (`part_c_text`):** Detecting spam SMS messages using NLP text preprocessing, stopword filtering, TF-IDF vectorization, Logistic Regression, and Linear SVM.
4. **Interactive UI (`UI`):** A native multi-page Streamlit dashboard (`ml_dashboard.py`) serving live predictions for all three trained `.joblib` model bundles.

---

## 📁 Repository Structure

```text
ML_project/
├── .streamlit/
│   └── config.toml                              # Custom Royal Indigo & Rose UI theme
├── UI/
│   └── ml_dashboard.py                          # Multi-page Streamlit web application
├── data/
│   ├── flowers/                                 # 5-class flower image dataset (4,317 images)
│   ├── insurance.csv                            # Medical insurance tabular dataset
│   ├── spam.csv                                 # English SMS spam dataset
│   └── arabic_sms_spam.csv                      # Arabic SMS spam dataset (experimental notebook)
├── part_a_numerical/
│   ├── medical_cost.ipynb                       # EDA, preprocessing, KNN & NumPy Linear Regression
│   └── medical_cost_model.joblib                # Saved Scikit-learn regression pipeline
├── part_b_image/
│   ├── flower_classification.ipynb              # Feature engineering, tuning & Stacking Ensemble
│   └── flower_classifier_bundle.joblib          # Saved Stacking model, HOG-PCA & LabelEncoder
├── part_c_text/
│   ├── text_classification.ipynb                # NLP preprocessing, TF-IDF, LR & LinearSVC
│   └── text_classification_models.joblib        # Saved LR, LinearSVC & TF-IDF vectorizer bundle
├── requirements.txt                             # Python dependencies
└── README.md
```

---

## 📊 Models & Performance Summary

### Part A: Medical Insurance Cost Prediction (Numerical)
- **Dataset:** Medical Insurance Cost Dataset (`1,338` records, `6` features: `age`, `sex`, `bmi`, `children`, `smoker`, `region`), injected with 5% synthetic missing values across features to test imputation robustness.
- **Preprocessing:** `ColumnTransformer` with median imputation + `StandardScaler` for numerical features, and mode imputation + `OneHotEncoder` for categorical features.
- **Bonus Implementation:** Custom **Linear Regression from scratch in NumPy** using batch gradient descent ($R^2 = 0.7132$), matching Scikit-learn's `LinearRegression` ($R^2 = 0.7129$).

| Model | MAE ($) | RMSE ($) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **KNN Regression ($K=7$)** *(Deployed)* | **4,206.34** | **6,219.54** | **0.73** |
| Linear Regression (Scikit-learn) | 4,719.89 | 6,455.43 | 0.71 |
| Linear Regression (NumPy Scratch) | 4,724.19 | 6,451.88 | 0.71 |

---

### Part B: Flower Species Classification (Image)
- **Dataset:** 4,317 flower images across 5 classes (`daisy`, `dandelion`, `rose`, `sunflower`, `tulip`), cleaned to `4,307` unique images after MD5 cross-class duplicate removal.
- **Feature Engineering (`160x160` RGB):**
  - **Color Histograms:** Circular-shifted HSV + CIE Lab histograms on the full image and center crop.
  - **Spatial Color Moments:** $3 \times 3$ grid circular hue moments, saturation/value stats, and Lab moments.
  - **Texture (LBP):** Uniform Local Binary Patterns across radii $R \in \{1, 2, 3\}$.
  - **Shape (HOG):** Histogram of Oriented Gradients compressed via `PCA(n_components=150)`.
  - Per-block L2 normalization with weighted concatenation (`1.3`, `1.0`, `1.1`, `0.9`).
- **Bonus Implementation:** Leak-free 5-fold Stratified **Stacking Ensemble** (pairing original and mirrored images per fold) combining SVC (RBF), XGBoost, Random Forest, Logistic Regression, and Cosine KNN.

| Model | Validation Accuracy | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: |
| **Stacking Ensemble** *(Deployed)* | **80.96%** | **78.52%** | **0.7830** |
| XGBoost (`depth=4, lr=0.1`) | 78.79% | 78.21% | 0.7814 |
| SVC (RBF Kernel, $C=5$) | 78.02% | 76.51% | 0.7639 |
| Logistic Regression ($C=5$) | 74.46% | 72.33% | 0.7203 |
| KNN ($K=21$, Cosine) | 73.53% | 69.55% | 0.6931 |
| K-Means Clustering ($K=40$, PCA=10) | 55.42% | 53.01% | 0.5300 |

---

### Part C: SMS Spam Detection (Text)
- **Dataset:** 5,176 unique SMS messages (`4,516` Ham, `660` Spam), balanced via training-set undersampling.
- **Pipeline:** Lowercasing, HTML/punctuation cleaning, NLTK English stopword filtering, `TfidfVectorizer(max_features=6000)`, and hyperparameter-tuned `LogisticRegression` & `LinearSVC` saved together in `text_classification_models.joblib`.
- **Additional Experiment:** Explored an Arabic SMS spam classification pipeline on `arabic_sms_spam.csv` using Unicode Arabic filtering (`\u0621-\u064A`) and Arabic stopwords.

| Model *(Deployed)* | Test Accuracy | Ham F1-Score | Spam Precision | Spam Recall | Spam F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression ($C=5$)** | **97.04%** | **0.98** | 0.85 | **0.94** | **0.89** |
| **Linear SVM ($C=0.1$)** | 96.78% | **0.98** | **0.86** | 0.90 | 0.88 |

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/lara-s88/ML_project.git
   cd ML_project
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Running the Streamlit Dashboard

Launch the interactive web application from the project root directory:

```bash
streamlit run UI/ml_dashboard.py
```

The dashboard opens in your browser at `http://localhost:8501` with four pages:
- **🏠 Home:** Overview of the three ML modules with quick navigation cards.
- **🌸 Flower Classification:** Upload a flower image (`.jpg`, `.jpeg`, `.png`) to view the predicted species, confidence score, and class probability distribution chart.
- **🏥 Medical Cost:** Adjust patient sliders and dropdowns (`age`, `sex`, `bmi`, `children`, `smoker`, `region`) to estimate annual medical insurance charges.
- **✉️ Text Classification:** Enter an SMS message to run simultaneous spam classification and probability visualization using Logistic Regression and Linear SVM.

---

## 👥 Team Members & Contributions

*Listed in ascending order by Student ID:*

| # | Name | Student ID | Assigned Module |
| :-: | :--- | :---: | :--- |
| 1 | **Abram Mamdouh Sadek Ibrahim** | `212400011` | 🖼️ Part B — Image Classification |
| 2 | **Lara Sameh Mohamed Ahmed** | `212400695` | 📊 Part A — Numerical Data & Regression |
| 3 | **Maryam Sayed Mahmoud Meizar** | `212400778` | ✉️ Part C — Text Classification & NLP |
| 4 | **Mennatullah Walid Abdelrahman Ali** | `212400816` | 📊 Part A — Numerical Data & Regression |
| 5 | **Mayar Ibrahim Mohamed Kamal** | `212400825` | ✉️ Part C — Text Classification & NLP |
| 6 | **Maryam Abdelbaky Mohamed Maher** | `212401307` | 🖼️ Part B — Image Classification |
