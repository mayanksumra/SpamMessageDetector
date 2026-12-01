import pandas as pd
from proto.marshal.compat import message
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("\n--- SMS Spam Detector ---")
print("Type 'exit' to quit.")

df = pd.read_csv('/Users/mayanksumra/Programming/Python Learning/SpamMessageDetector/sms+spam+collection/Epanded Diverse Dataset/SMSSpamCollection_expanded_v2', sep="\t", header=None, names=["Label", "Message"])

X = df["Message"]
y = df["Label"]

vectorizer = TfidfVectorizer()

X_numeric = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_numeric, y)

while True:
    user_message = input("\nEnter an SMS message: ")

    if user_message.lower() == "exit":
        print("Exiting Spam Detector...")
        break

    user_message_numeric = vectorizer.transform([user_message])

    y_prob = model.predict_proba(X_numeric)[:, 1]
    threshold = 0.5

    spam_probability = model.predict_proba(user_message_numeric)[0][1]

    if spam_probability >= threshold:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")

    print(f"Spam Probability: {spam_probability:.2%}")