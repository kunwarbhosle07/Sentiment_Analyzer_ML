# Case Study 186: Customer Feedback Sentiment Analysis — Short Report

## 1. Selected Model
After comparing **Multinomial Naive Bayes**, **Logistic Regression**, and **LinearSVC** on 180 test reviews (20% of the 900-review synthetic dataset), **Logistic Regression** was selected as the final model. It achieved the highest **Macro F1-Score (0.9721)** and **97% Accuracy**, with balanced precision and recall across all three classes (`positive`, `negative`, and `neutral`).

The model is packaged inside a scikit-learn `Pipeline` with `TfidfVectorizer` and saved as `sentiment_model.joblib`. Using a `Pipeline` ensures that any new review entered by a user goes through the exact same TF-IDF transformation used during training.

## 2. Deployment
The application is built using **Streamlit** (`app.py`) and is ready for deployment on **Streamlit Community Cloud**:
- Users enter a customer review in a text box and click **Predict**.
- The app applies the same `clean_text()` function used in the notebook (lowercasing, removing non-letters, and trimming extra spaces), warns if the input is empty, and displays the predicted sentiment (`Positive`, `Negative`, or `Neutral`).
- Exact library versions are pinned in `requirements.txt` (`pandas==3.1.2`, `scikit-learn==1.10.0`, `joblib==1.6.0`, `streamlit==1.68.0`) to ensure consistent behavior between local training and cloud deployment.

## 3. Limitations
- **Sarcasm:** Sarcastic positive words (e.g., *"Oh great, another broken charger"*) are often predicted as positive.
- **Mixed Opinions:** Reviews containing both positive and negative points are forced into a single category.
- **Negation:** Single-word TF-IDF features can struggle with phrases like *"not good"* when `"good"` has a strong positive weight.
- **Unknown Words:** Vocabulary not present in the training set is ignored.
- **Synthetic Dataset:** The 900-review dataset is synthetic; real-world customer reviews with emojis, regional slang, and diverse phrasing would require a larger, real dataset.
