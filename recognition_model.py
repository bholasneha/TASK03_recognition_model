import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


data = {
    "text": [
        "I love this product",
        "This is amazing",
        "Very good experience",
        "Excellent service",
        "I am happy",
        "I hate this",
        "Very bad product",
        "Worst experience",
        "Not good",
        "Terrible service"
    ],
    "label": [
        "Positive",
        "Positive",
        "Positive",
        "Positive",
        "Positive",
        "Negative",
        "Negative",
        "Negative",
        "Negative",
        "Negative"
    ]
}

df = pd.DataFrame(data)

# Convert text into numerical features
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# User input
user_text = input("Enter a review: ")

# Transform user text
user_vector = vectorizer.transform([user_text])

# Predict sentiment
prediction = model.predict(user_vector)

print("Sentiment:", prediction[0])