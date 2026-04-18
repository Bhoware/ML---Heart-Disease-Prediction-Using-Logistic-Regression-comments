Heart Disease Prediction (Framingham Dataset)

## Overview
Built a Logistic Regression model to predict 10-year risk of coronary heart disease.

## Key Work
- Data preprocessing (handling missing values, feature scaling)
- Model training using Logistic Regression
- Evaluation using:
  - Confusion Matrix
  - ROC-AUC
  - Threshold tuning

## Important Insight
Default threshold (0.5) was not optimal.
Lowering threshold improved recall significantly, reducing false negatives.

## Results
- Best threshold ≈ 0.40
- Recall ≈ 80%
- Tradeoff: increased false positives

## Learning
- ROC curve does not give "best threshold"
- Threshold must be chosen based on problem objective
- Precision-Recall tradeoff is critical in imbalanced datasets

## Tech Used
Python, pandas, sklearn, matplotlib, seaborn
