import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from preprocess import clean_text

# Find project folders
BASE_DIR = Path(__file__).resolve().parent.parent

# Load dataset
data = pd.read_csv(BASE_DIR / "dataset" / "emails.csv")

# Check dataset
data = data.dropna(subset=["email_text", "label"])

# Clean email messages
emails = data["email_text"].astype(str).apply(clean_text)
labels = data["label"].astype(str)

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(emails)

# Train machine learning model
model = LogisticRegression()
model.fit(X, labels)

# Save trained model and vectorizer
output_folder = BASE_DIR / "model"
output_folder.mkdir(exist_ok=True)

joblib.dump(
    {"vectorizer": vectorizer, "classifier": model},
    output_folder / "phishing_model.pkl"
)

print("Model trained successfully!")
print("Model saved in model folder.")