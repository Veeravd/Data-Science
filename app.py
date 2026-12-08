import joblib
import pandas as pd
import streamlit as st

model = joblib.load('logistic_model.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('feature_columns.pkl')

st.title('Titanic Survival Prediction')

pclass = st.selectbox('Passenger Class', [1, 2, 3])
sex = st.selectbox('Sex', ['male', 'female'])
age = st.number_input('Age', 0.0, 100.0, 30.0)
sibsp = st.number_input('Siblings/Spouses aboard', 0, 10, 0)
parch = st.number_input('Parents/Children aboard', 0, 10, 0)
fare = st.number_input('Fare', 0.0, 600.0, 32.0)
embarked = st.selectbox('Embarked', ['C', 'Q', 'S'])

if st.button('Predict'):
    row = {
        'Pclass': pclass,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'Sex_male': 1 if sex == 'male' else 0,
        'Embarked_Q': 1 if embarked == 'Q' else 0,
        'Embarked_S': 1 if embarked == 'S' else 0,
    }
    X_new = pd.DataFrame([row])[columns]
    X_scaled = scaler.transform(X_new)

    pred = model.predict(X_scaled)[0]
    prob = model.predict_proba(X_scaled)[0][1]

    if pred == 1:
        st.success(f'Survived (probability: {prob:.2f})')
    else:
        st.error(f'Did not survive (probability: {prob:.2f})')
