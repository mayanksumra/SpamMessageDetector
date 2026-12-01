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

df = pd.read_csv('/Users/mayanksumra/Programming/Python Learning/SpamMessageDetector/sms+spam+collection/Epanded Diverse Dataset/SMSSpamCollection_expanded_v2', sep="\t", header=None, names=["Label", "Message"])

print(df.head())
print("")

print("Dataset Shape: ", df.shape)
print("")

print(df.columns)
print("")

df.info()
print("")

print(df.isnull().sum())
print("")

print(df.dtypes)
print("")

df["Label"] = df["Label"].map({
    "ham":0,
    "spam":1
})

print(df.head())
print("")

# TF-IDF is Term Frequency Inverse Document Frequency

X = df["Message"]
y = df["Label"]
#

#
# X_numeric = vectorizer.fit_transform(X)
#
# print(X_numeric.shape)
# print("")
#
# print(X_numeric[:5].toarray())
# print("")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

vectorizer = TfidfVectorizer()

X_train_numeric = vectorizer.fit_transform(X_train)
X_test_numeric = vectorizer.transform(X_test) #Only transform not fit

model = LogisticRegression()
model.fit(X_train_numeric, y_train)

y_prob = model.predict_proba(X_test_numeric)[:,1]
threshold = 0.25
y_pred = (y_prob >= threshold).astype(int)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n ", cm)

acc = accuracy_score(y_test, y_pred)
print("Accuracy: " + str(acc))

pre = precision_score(y_test, y_pred)
print("Precision Score: " + str(pre))

rs = recall_score(y_test, y_pred)
print("Recall Score: " + str(rs))

f1 = f1_score(y_test, y_pred)
print("F1 Score: " + str(f1))



