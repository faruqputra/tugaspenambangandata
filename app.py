import streamlit as st
import joblib
import numpy as np

model = joblib.load("model_dt.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Prediksi Osteoporosis - Decision Tree")

age = st.number_input("Age", 18, 100, 30)
gender = st.selectbox("Gender (0=Female,1=Male)", [0,1])
hormonal = st.selectbox("Hormonal Changes (0=Normal,1=Postmenopausal)", [0,1])
family = st.selectbox("Family History (0=No,1=Yes)", [0,1])
race = st.selectbox("Race (0=African American,1=Asian,2=Caucasian)", [0,1,2])
weight = st.selectbox("Body Weight (0=Normal,1=Underweight)", [0,1])
calcium = st.selectbox("Calcium Intake (0=Adequate,1=Low)", [0,1])
vitd = st.selectbox("Vitamin D (0=Insufficient,1=Sufficient)", [0,1])
activity = st.selectbox("Physical Activity (0=Active,1=Sedentary)", [0,1])
smoke = st.selectbox("Smoking (0=No,1=Yes)", [0,1])
alcohol = st.selectbox("Alcohol (0=None,1=Moderate)", [0,1])
medical = st.selectbox("Medical Condition (0=Hyper,1=None,2=RA)", [0,1,2])
meds = st.selectbox("Medication (0=Corticosteroids,1=None)", [0,1])
fracture = st.selectbox("Prior Fracture (0=No,1=Yes)", [0,1])

data = np.array([[age,gender,hormonal,family,race,weight,calcium,vitd,
                  activity,smoke,alcohol,medical,meds,fracture]])

data_scaled = scaler.transform(data)

if st.button("Prediksi"):
    hasil = model.predict(data_scaled)
    if hasil[0] == 1:
        st.error("Berisiko Osteoporosis")
    else:
        st.success("Tidak Berisiko Osteoporosis")
