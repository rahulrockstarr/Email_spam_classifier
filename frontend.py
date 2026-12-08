
import streamlit as st
import pickle
import re
import string
import nltk
import spacy

from nltk.corpus import stopwords

# --------------------------------
# Load trained models
# --------------------------------

@st.cache_resource
def load_models():

    with open("rf_model.pkl", "rb") as f:
        rf = pickle.load(f)

    with open("tfidf_vectorizer.pkl", "rb") as f:
        tfidf = pickle.load(f)

    # Load stopwords
    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        stop_words = set(stopwords.words("english"))

    # Load spaCy model
    nlp = spacy.load("en_core_web_sm")

    return rf, tfidf, stop_words, nlp


rf, tfidf, stop_words, nlp = load_models()


# --------------------------------
# Text preprocessing
# --------------------------------

def preprocess_text(text):

    # Lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove stopwords
    words = [
        word for word in text.split()
        if word not in stop_words
    ]

    text = " ".join(words)

    # Lemmatization
    doc = nlp(text)

    text = " ".join([
        token.lemma_ for token in doc
    ])

    return text


# --------------------------------
# Streamlit UI
# --------------------------------

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Detector")

st.write(
    "Enter an SMS message below to check "
    "whether it is Spam or Ham."
)

message = st.text_area(
    "Enter your SMS message:",
    placeholder="Example: Congratulations! You won a free prize...",
    height=150
)

if st.button("Predict", type="primary"):

    if not message.strip():

        st.warning("Please enter an SMS message.")

    else:

        # Preprocess input
        cleaned_text = preprocess_text(message)

        if not cleaned_text.strip():

            st.warning(
                "No meaningful text remains after preprocessing."
            )

        else:

            # Generate TF-IDF features
            message_vector = tfidf.transform(
                [cleaned_text]
            )

            # Predict
            prediction = rf.predict(message_vector)[0]

            # Prediction probability
            probabilities = rf.predict_proba(
                message_vector
            )[0]

            spam_index = list(rf.classes_).index(1)
            confidence = probabilities[spam_index] * 100

            st.divider()

            if prediction == 1:

                st.error("🚨 SPAM MESSAGE")

                st.write(
                    f"Spam probability: {confidence:.2f}%"
                )

            else:

                st.success("✅ HAM (NOT SPAM)")

                st.write(
                    f"Spam probability: {confidence:.2f}%"
                )

            with st.expander("View preprocessing result"):
                st.write(cleaned_text)
