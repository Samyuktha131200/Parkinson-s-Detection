# Parkinson's Disease Detection using Machine Learning

A comparative study of **Random Forest** and **Support Vector Machine (SVM)** for detecting Parkinson's disease using biomedical voice measurements.

**Author:** Samyuktha Vadrevu

---

## Overview

Parkinson's disease affects over 10 million people worldwide. Early detection is critical. This project uses voice-based biomedical features to classify patients as healthy or having Parkinson's disease, comparing the performance of two machine learning models.

## Results

| Model | Accuracy | False Negatives |
|-------|----------|-----------------|
| Random Forest | **94.87%** | 0 |
| SVM | 89.74% | 0 |

Random Forest is the better performing model with fewer misclassifications.

## Dataset

- **Source:** [UCI Parkinson's Dataset](https://archive.ics.uci.edu/ml/datasets/parkinsons)
- **Samples:** 195 patients (147 with Parkinson's, 48 healthy)
- **Features:** 22 biomedical voice measurements
- **Target:** `status` — 1 = Parkinson's, 0 = Healthy

## Project Structure

```
parkinsons-detection/
│
├── parkinsons.py              # Main ML code
├── pk_dataset.txt             # Dataset
├── rf_confusion_matrix.png    # Random Forest confusion matrix
├── svm_confusion_matrix.png   # SVM confusion matrix
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/parkinsons-detection.git
cd parkinsons-detection
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the model**
```bash
python parkinsons.py
```

## Dependencies

- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib

## Methodology

1. **Data Preprocessing** — dropped irrelevant columns, split features/target, applied StandardScaler
2. **Train/Test Split** — 80% training, 20% testing
3. **Model Training** — Random Forest (100 trees) and SVM (RBF kernel)
4. **Evaluation** — accuracy score and confusion matrix with percentages

## Key Findings

- Both models achieved **zero false negatives** — no Parkinson's patient was missed
- Random Forest outperformed SVM in accuracy (94.87% vs 89.74%)
- Voice biomarkers are strong predictors of Parkinson's disease

## Future Improvements

- Add deep learning models (LSTM on raw audio)
- Real-time voice input via microphone
- Deploy as a Streamlit web app
- Handle class imbalance using SMOTE

## Disclaimer

This is an academic project. It is not a medical-grade diagnostic tool and should not be used as a substitute for professional medical advice.
