# Email Spam Classifier

A machine learning project that classifies messages as **Spam** or **Not Spam**. Text is cleaned and converted to **TF-IDF** features, then classified by a **Random Forest** model. The project includes the full training notebook and a frontend app for trying out messages.

## Features

- Text preprocessing pipeline (cleaning and normalization of raw messages)
- TF-IDF vectorization with a Random Forest classifier
- Spam probability shown alongside the predicted label
- Interactive frontend for testing messages
- Pre-trained model and vectorizer included, so no retraining is needed to run the app

## Project Structure

```
Email_spam_classifier/
├── email-spam-classifier.ipynb   # EDA, preprocessing, training and evaluation
├── spam.csv                      # Labelled dataset (spam / ham messages)
├── rf_model.pkl                  # Trained Random Forest model
├── tfidf_vectorizer.pkl          # Fitted TF-IDF vectorizer
├── frontend.py                   # Frontend app and preprocessing helper
└── README.md
```

## Tech Stack

- **Language:** Python
- **ML:** Scikit-learn (TF-IDF, Random Forest), Pandas, NumPy
- **Frontend:** Streamlit

## How It Works

1. **Preprocess:** the raw message is cleaned (lowercasing, removing noise and normalizing text).
2. **Vectorize:** the cleaned text is converted to numerical features with the saved TF-IDF vectorizer.
3. **Predict:** the Random Forest classifies the message and gives the probability of each class.
4. **Display:** the app shows `Spam` or `Not Spam` along with the spam probability.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/rahulrockstarr/Email_spam_classifier.git
cd Email_spam_classifier
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install scikit-learn pandas numpy nltk streamlit
```

> Use the same `scikit-learn` version the model was trained with, because pickled models can fail to load across versions.

### 3. Run the app

```bash
streamlit run frontend.py
```

Open the local URL shown in the terminal, type or paste a message, and check the prediction.

### Retrain the model

Open `email-spam-classifier.ipynb` and run all cells. The notebook reads `spam.csv`, preprocesses the text, trains the model and evaluates it. Re-export `rf_model.pkl` and `tfidf_vectorizer.pkl` to update the saved model.

## Results

| Metric    | Score |
|-----------|-------|
| Accuracy  | –     |
| Precision | –     |
| Recall    | –     |
| F1-score  | –     |

*(Fill in from the notebook's evaluation.)*

## Future Improvements

- Compare other models (Naive Bayes, SVM, Logistic Regression, transformer-based models)
- Containerize with Docker and deploy to the cloud
- Add a `requirements.txt` with pinned versions

## Author

**Rahul Shah**
[GitHub](https://github.com/rahulrockstarr) · [LinkedIn](https://linkedin.com/in/rahul-shah-42b77525b) · [Kaggle](https://www.kaggle.com/rahulrockstarrr)
