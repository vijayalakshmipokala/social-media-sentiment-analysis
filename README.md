Social Media Sentiment Analysis (Advanced NLP Project)

Project Overview :

This project performs sentiment analysis on social media text using Natural Language Processing (NLP) and machine learning.
The goal is to classify user-generated text into positive, negative, or neutral sentiment based on linguistic patterns.
The project follows a full data science workflow — from raw text preprocessing to model comparison and final deployment-ready inference.
Problem Statement
Social media platforms generate massive volumes of unstructured text.
Manually analyzing sentiment is infeasible, so automated sentiment classification is required to understand public opinion, feedback, and trends.
Dataset
Source: Twitter sentiment dataset
Size: ~27,000 text samples
Columns used:
text – raw tweet content
sentiment – sentiment label (positive / negative / neutral)
Project Workflow


1. Data Loading & Exploration
Loaded CSV dataset using pandas
Checked dataset shape, missing values, and class distribution


2. Text Preprocessing
Applied multiple NLP cleaning steps:
Lowercasing
URL removal
Mention (@user) removal
Hashtag symbol removal
Punctuation removal
Whitespace normalization
Result: clean and consistent text ready for modeling.


3. Feature Engineering
Used TF-IDF Vectorization
Converted text into numerical features
Limited noise while preserving important terms


4. Train–Test Split
80% training data
20% testing data
Stratified split to preserve sentiment distribution


5. Models Trained
The following models were trained and evaluated:
Logistic Regression (Baseline)
Logistic Regression (Hyperparameter Tuned)
Naive Bayes
Linear Support Vector Machine (SVM)


6. Model Evaluation
Evaluation metrics used:
Accuracy
Precision
Recall
F1-Score (primary metric)
Confusion matrices were generated and saved for visual analysis.

Model Performance Comparison
Model
Accuracy
Precision
Recall
F1-Score
Logistic Regression
0.6809
0.6937
0.6809
0.6816
Logistic Regression (Tuned)
0.6796
0.6811
0.6796
0.6801
Linear SVM
0.6668
0.6676
0.6668
0.6671
Naive Bayes
0.6354
0.6706
0.6354
0.6327



=> Final Model Selection
Baseline Logistic Regression was selected as the final model because:
Highest F1-Score
Stable performance
Simple and interpretable
Efficient for large-scale inference



=>Model Persistence
The final trained model and TF-IDF vectorizer were saved using joblib:
final_logistic_model.pkl
tfidf_vectorizer.pkl
This allows the model to be reused without retraining.

project structure:
social-media-sentiment-analysis/
│
├── data/                # Dataset files
├── notebooks/           # Jupyter notebooks
├── src/                 # Source code
│   ├── final_logistic_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── predict.py
├── visuals/             # Confusion matrices and plots
├── requirements.txt
└── README.md




Tools & Technologies:
Python
Pandas, NumPy
Scikit-learn
TF-IDF Vectorization
Matplotlib, Seaborn
Joblib