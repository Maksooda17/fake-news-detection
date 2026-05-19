import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
import pickle

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true])

# Shuffle data (VERY IMPORTANT)
data = data.sample(frac=1).reset_index(drop=True)

# Keep only required columns
data = data[["text", "label"]]

# Split features and labels
x = data["text"]
y = data["label"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Improved TF-IDF Vectorizer
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=5,
    ngram_range=(1, 2)
)

# Convert text to numbers
x_train_vector = vectorizer.fit_transform(x_train)
x_test_vector = vectorizer.transform(x_test)

# Better ML Model
model = PassiveAggressiveClassifier(max_iter=50)

# Train model
model.fit(x_train_vector, y_train)

# Predict
prediction = model.predict(x_test_vector)

# Accuracy
accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

# Save model + vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model saved successfully")