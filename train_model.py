import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
import joblib

# Load Dataset
data = pd.read_csv("Indian-Name.csv", encoding='latin1')

# Select columns
data = data[['Name','Target']]

X = data['Name']
y = data['Target']

# Stronger text features
vectorizer = TfidfVectorizer(
    analyzer='char',
    ngram_range=(1,5)
)

X = vectorizer.fit_transform(X)

# Split Data
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Better Model
model = LinearSVC()

# Train
model.fit(X_train,y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test,y_pred)

print("Accuracy:", accuracy*100,"%")

# Save Model
joblib.dump(model,"gender_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")

print("Model Saved Successfully!")