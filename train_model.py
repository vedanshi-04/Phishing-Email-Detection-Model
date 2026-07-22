import os
import re
import joblib
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

# -----------------------------
# Download Dataset
# -----------------------------
path = kagglehub.dataset_download(
    "naserabdullahalam/phishing-email-dataset"
)

csv_path = os.path.join(path, "phishing_email.csv")
df = pd.read_csv(csv_path)

print("Dataset Loaded Successfully")
print(df.head())


# -----------------------------
# Feature Extraction Functions
# -----------------------------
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
    return len(re.findall(r"http[s]?://|www\.", str(text).lower()))


def keyword_count(text):
    text = str(text).lower()
    return sum(word in text for word in keywords)


def exclamation_count(text):
    return str(text).count("!")


def digit_count(text):
    return sum(ch.isdigit() for ch in str(text))


# -----------------------------
# Create Extra Features
# -----------------------------
df["url_count"] = df["text_combined"].apply(url_count)
df["keyword_count"] = df["text_combined"].apply(keyword_count)
df["exclamation_count"] = df["text_combined"].apply(exclamation_count)
df["digit_count"] = df["text_combined"].apply(digit_count)

# -----------------------------
# TF-IDF Features
# -----------------------------
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

text_features = vectorizer.fit_transform(df["text_combined"])

# -----------------------------
# Numeric Features
# -----------------------------
extra_features = df[
    [
        "url_count",
        "keyword_count",
        "exclamation_count",
        "digit_count"
    ]
].values

# Combine Features
X = hstack([text_features, extra_features])

y = df["label"]

# -----------------------------
# Train Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Accuracy
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy :", accuracy)

# -----------------------------
# Confusion Matrix
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix\n")
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.colorbar()

plt.xticks([0, 1], ["Safe", "Phishing"])
plt.yticks([0, 1], ["Safe", "Phishing"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i][j],
                 ha="center",
                 va="center",
                 color="black")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

# -----------------------------
# Classification Report
# -----------------------------
print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel Saved Successfully")