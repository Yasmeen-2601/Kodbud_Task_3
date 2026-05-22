import streamlit as st
import pandas as pd
import numpy as np
import pickle

model = pickle.load(open("model/student_model.pkl", "rb"))
model_columns = pickle.load(open("model/model_columns.pkl", "rb"))

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict Math Score using student information")
st.markdown("---")

gender = st.selectbox(
    "Gender",
    ["male", "female"]
)
race = st.selectbox(
    "Race/Ethnicity",
    ["group A", "group B", "group C", "group D", "group E"]
)
education = st.selectbox(
    "Parental Level of Education",
    [
        "high school",
        "some high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
)
lunch = st.selectbox(
    "Lunch",
    ["standard", "free/reduced"]
)
test_prep = st.selectbox(
    "Test Preparation Course",
    ["none", "completed"]
)
reading_score = st.slider(
    "Reading Score",
    0,
    100,
    70
)
writing_score = st.slider(
    "Writing Score",
    0,
    100,
    70
)

if st.button("Predict Math Score"):

    input_dict = {
        "reading score": reading_score,
        "writing score": writing_score
    }
    input_df = pd.DataFrame([input_dict])
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    if gender == "male":
        input_df["gender_male"] = 1
    if race == "group B":
        input_df["race/ethnicity_group B"] = 1
    elif race == "group C":
        input_df["race/ethnicity_group C"] = 1
    elif race == "group D":
        input_df["race/ethnicity_group D"] = 1
    elif race == "group E":
        input_df["race/ethnicity_group E"] = 1
    if education == "bachelor's degree":
        input_df["parental level of education_bachelor's degree"] = 1
    elif education == "master's degree":
        input_df["parental level of education_master's degree"] = 1
    elif education == "some college":
        input_df["parental level of education_some college"] = 1
    elif education == "some high school":
        input_df["parental level of education_some high school"] = 1
    elif education == "high school":
        input_df["parental level of education_high school"] = 1
    if lunch == "standard":
        input_df["lunch_standard"] = 1
    if test_prep == "none":
        input_df["test preparation course_none"] = 1
    input_df = input_df[model_columns]
    prediction = model.predict(input_df)
    math_score = prediction[0]
    st.success(f"Predicted Math Score: {math_score:.2f}")
    if math_score >= 90:
        st.balloons()
        st.success("Excellent Student!")
    elif math_score >= 75:
        st.info("Good Performance!")
    elif math_score >= 50:
        st.warning("Average Performance")
    else:
        st.error("Needs Improvement")
    st.subheader("Student Scores")
    chart_data = pd.DataFrame({
        "Scores": [
            reading_score,
            writing_score,
            math_score
        ]
    },
    index=[
        "Reading",
        "Writing",
        "Predicted Math"
    ])

    st.bar_chart(chart_data)