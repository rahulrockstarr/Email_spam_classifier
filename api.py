from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI(title="SMS Spam Classifier API")
#helper functions
from frontend import preprocess_text
# Load trained models
with open("rf_model.pkl", "rb") as f:
    rf = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)


# Request schema
class Message(BaseModel):
    message: str


# Your prediction endpoint
@app.post("/predict")
def predict_spam_api(data: Message):

    message = data.message

    # Preprocess message
    cleaned_text = preprocess_text(message)

    # Convert text into TF-IDF features
    vector = tfidf.transform([cleaned_text])

    # Prediction
    prediction = rf.predict(vector)[0]

    # Probability
    probabilities = rf.predict_proba(vector)[0]
    spam_index = list(rf.classes_).index(1)

    spam_probability = probabilities[spam_index] * 100

    result = "Spam" if prediction == 1 else "Not Spam"

    return {
        "message": message,
        "prediction": result,
        "spam_probability": round(float(spam_probability), 2)
    }