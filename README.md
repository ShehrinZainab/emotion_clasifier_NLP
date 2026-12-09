# emotion_clasifier_NLP

# Emotion Classification using NLP

A multiclass text classification project that predicts the **emotion** expressed in a sentence, with a Streamlit web app for live predictions.

## Project Overview
- **Task:** Multiclass text classification (11 emotion classes)
- **Classes:** anger, empty, enthusiasm, fun, happiness, hate, love, neutral, relief, sadness, surprise
- **Input column:** `text`
- **Target column:** `emotion`
- **Dataset source:** https://www.kaggle.com/datasets/prajwalnayakat/text-emotion
-**Streamlit_app_link:** https://emotionclasifiernlp.streamlit.app

## Methodology
1. **Preprocessing:** lowercasing, removing URLs, mentions, HTML tags, digits, punctuation and emojis, and removing stopwords (negations like "not" are kept)
2. **Text representation:** TF-IDF (unigrams and bigrams)
3. **Models trained:** Multinomial Naive Bayes, Logistic Regression, Linear SVM
4. **Evaluation:** Accuracy, Precision, Recall, F1-score and Confusion Matrix

## Results

| Model | Accuracy | F1 (weighted) |
|---|---|---|
| Linear SVM | 80.7% | 0.808 |
| Logistic Regression | 79.9% | 0.800 |
| Multinomial Naive Bayes | 65.5% | 0.659 |

Linear SVM scored highest, but **Logistic Regression** is used in the app because it gives probability (confidence) scores for each class.

## Web App
**Live app:** PASTE YOUR STREAMLIT LINK HERE

Users type a sentence and the app shows the predicted emotion, the confidence score, and the probability of every class.

## Project Structure
```
├── app.py                # Streamlit web app
├── preprocess.py         # Text cleaning function
├── train.py              # Training and evaluation code
├── final_dataset.csv     # Dataset
├── requirements.txt      # Required libraries
├── model/                # Saved model, vectorizer, label encoder
└── results/              # Confusion matrices, reports, comparison table
```

## Run Locally
```
pip install -r requirements.txt
streamlit run app.py
```
