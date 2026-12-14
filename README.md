# Machine Learning Approaches for Circadian Gene Expression Analysis

# Overview
This project investigates the relationship between chromatin-associated features and circadian gene expression using machine learning approaches. It focuses on predicting RNA expression, classifying CLOCK-associated genes based on their peak phases, and identifying influential epigenetic features.

# Research Objectives
- Evaluate machine learning models for circadian RNA expression prediction.
- Investigate cross-phase generalization between day and night expression patterns.
- Classify CLOCK-associated expression profiles based on their peak phases.
- Identify influential chromatin features contributing to gene expression and circadian classification.

# Methodology
# 1. Gene Expression Prediction
Established machine learning benchmarks using:
- Random Forest
- XGBoost
- Linear Regression
- Support Vector Regression (SVR)
Random Forest achieved R² values ranging from 0.512 to 0.557.
Cross-phase generalization was assessed using separate day (CT0–CT8) and night (CT12–CT20) models.

# 2. Circadian Gene Classification
- Analysed 1,654 CLOCK-associated expression profiles.
- Stratified profiles by peak phase using eJTK_CYCLE.
- Investigated rhythmicity using ARSER.
- Applied Random Forest classification, achieving macro F1 scores of 0.70–0.80.

# 3. Model Interpretability
Applied phase-specific SHAP analysis and feature ablation to investigate the contribution of chromatin-associated features.
Key observations included:
- H3K27ac and H3K36me3 were identified as important predictors of RNA expression.
- H3K79me2 was influential in circadian gene classification.

# Technologies and Methods
- Python
- Scikit-learn
- XGBoost
- Random Forest
- Support Vector Regression
- SHAP
- eJTK_CYCLE
- ARSER
- Pandas
- NumPy

# Research Focus
- Computational biology
- Circadian gene regulation
- Epigenetic modifications
- Machine learning
- Model interpretability
- Gene expression analysis

# Research Status
The repository contains selected implementation files and experimental materials. Further details are subject to research and data-sharing permissions.
