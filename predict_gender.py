import joblib

model=joblib.load("gender_model.pkl")
vectorizer=joblib.load("vectorizer.pkl")

while True:

    name=input("Enter Name: ")

    data=vectorizer.transform([name])

    prediction=model.predict(data)

    if prediction[0]==1:
        print("Prediction: Male")

    else:
        print("Prediction: Female")