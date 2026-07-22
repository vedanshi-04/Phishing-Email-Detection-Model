import re
import joblib
import numpy as np
from scipy.sparse import hstack

# Load trained model
model = joblib.load("models/model.pkl")

# Load TF-IDF Vectorizer
vectorizer = joblib.load("models/vectorizer.pkl")

# Same keywords used during training
keywords = [
    "click",
    "verify",
    "bank",
    "password",
    "login",
    "urgent",
    "account",
    "free",
    "winner",
    "update"
]


def url_count(text):
    return len(re.findall(r"http[s]?://|www\.", text.lower()))


def keyword_count(text):
    text = text.lower()
    return sum(word in text for word in keywords)


def exclamation_count(text):
    return text.count("!")


def digit_count(text):
    return sum(ch.isdigit() for ch in text)


def predict_email():
    print("\n===== Phishing Email Detection =====\n")

    email = input("Enter Email Text:\n\n")

    # TF-IDF Feature
    text_feature = vectorizer.transform([email])

    # Extra Features
    extra = np.array([[
        url_count(email),
        keyword_count(email),
        exclamation_count(email),
        digit_count(email)
    ]])

    # Combine Features
    final_feature = hstack([text_feature, extra])

    prediction = model.predict(final_feature)

    probability = model.predict_proba(final_feature)

    print("\nPrediction Confidence:")

    print(f"Safe      : {probability[0][0]*100:.2f}%")
    print(f"Phishing : {probability[0][1]*100:.2f}%")

    if prediction[0] == 1:
        print("\nResult : PHISHING EMAIL")
    else:
        print("\nResult : SAFE EMAIL")