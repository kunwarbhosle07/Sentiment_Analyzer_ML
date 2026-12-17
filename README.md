# Customer Feedback Sentiment Analysis System (Case Study 186)

An e-commerce customer review sentiment classifier that categorizes reviews into **positive**, **negative**, or **neutral** using TF-IDF and scikit-learn, deployed with Streamlit.

## Problem Statement
E-commerce platforms receive thousands of customer reviews daily. Manually reading and categorizing them is slow and expensive. This project automates sentiment classification so teams can quickly identify satisfied customers, complaints, and neutral feedback.

## Dataset
- **File:** `reviews.csv`
- **Size:** 900 **synthetic** customer reviews (300 positive, 300 negative, 300 neutral), created specifically for this case study.
- **Columns:** `review`, `sentiment`
- **Variety:** Covers multiple product categories (electronics, clothing, kitchenware, accessories) with short/long text, negations (e.g., `"not good"`), mixed opinions, and minor spelling mistakes.

## Steps Followed
1. **Load Data:** Read `reviews.csv` with `pandas` and inspect shape and class balance.
2. **Text Cleaning:** Lowercase text, remove non-letter characters, and normalize spaces (keeping negation words like `"not"`).
3. **Tokenisation:** Split cleaned text into words (`split()`), and use `TfidfVectorizer` to convert words into numerical features.
4. **Train/Test Split:** 80% training (720 reviews) and 20% testing (180 reviews) with `stratify=y` and `random_state=42`.
5. **Model Training:** Train three scikit-learn Pipelines (`TfidfVectorizer` + classifier): Multinomial Naive Bayes, Logistic Regression, and LinearSVC.
6. **Evaluation & Selection:** Compare Accuracy, Macro Precision, Macro Recall, and Macro F1-score. Select Logistic Regression (highest Macro F1-score: `0.9721`) and save it as `sentiment_model.joblib`.
7. **Web App:** Build a simple Streamlit interface (`app.py`) to accept a review and display the predicted sentiment.

## Model Comparison

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :---: | :---: | :---: | :---: |
| Multinomial Naive Bayes | 0.97 | 0.97 | 0.97 | 0.97 |
| **Logistic Regression** | **0.97** | **0.97** | **0.97** | **0.9721** |
| LinearSVC | 0.96 | 0.96 | 0.96 | 0.96 |

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployed App
- **Live URL:** `<Add your Streamlit Community Cloud URL here after deploying>`

## Limitations
- **Sarcasm:** Sentences like *"Oh great, another broken charger"* are often misclassified as positive due to words like `"great"`.
- **Mixed Opinions:** Reviews with both praise and complaints (e.g., *"good quality but delivery was late"*) can confuse a single-label classifier.
- **Negation:** Because `TfidfVectorizer` uses single words (unigrams) by default, `"not good"` may still be influenced by `"good"`.
- **Unknown Words:** Words or slang not seen during training are ignored by `TfidfVectorizer`.
- **Synthetic Data:** The model is trained on 900 synthetic reviews, so real-world e-commerce reviews with domain-specific slang or emojis may have lower accuracy.
