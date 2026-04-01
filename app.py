import streamlit as st
import pandas as pd
import numpy as np
import pickle

from tensorflow.keras.models import load_model

# Load models
rf = pickle.load(open("rf.pkl", "rb"))
dt = pickle.load(open("dt.pkl", "rb"))
lr = pickle.load(open("lr.pkl", "rb"))

nn_model = load_model("ipl_nn_model.h5", compile=False)

# Title
st.title("IPL Score Prediction Dashboard")

# Load dataset
ipl = pd.read_csv(r"C:\Users\Aleky\Downloads\archive (2)\IPL.csv")

# Team List
teams = sorted(ipl['batting_team'].unique())

# Sidebar
st.sidebar.header("Match Details")

batting_team = st.sidebar.selectbox("Batting Team", teams)
bowling_team = st.sidebar.selectbox("Bowling Team", teams)

over = st.sidebar.slider("Over", 0, 20, 5)
ball = st.sidebar.slider("Ball", 0, 6, 2)
wicket = st.sidebar.slider("Wickets", 0, 10, 2)
runs = st.sidebar.slider("Current Runs", 0, 250, 50)

# Encode teams
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
ipl['batting_team'] = le.fit_transform(ipl['batting_team'])
ipl['bowling_team'] = le.fit_transform(ipl['bowling_team'])

batting_team = le.transform([batting_team])[0]
bowling_team = le.transform([bowling_team])[0]

# Input Data
input_data = np.array([[batting_team, bowling_team, over, ball, wicket, runs]])

# Predict button
if st.button("Predict Score"):

    rf_pred = rf.predict(input_data)[0]
    dt_pred = dt.predict(input_data)[0]
    lr_pred = lr.predict(input_data)[0]
    nn_pred = nn_model.predict(input_data)[0][0]

    st.subheader("Predictions")

    st.write("Random Forest Prediction:", int(rf_pred))
    st.write("Decision Tree Prediction:", int(dt_pred))
    st.write("Linear Regression Prediction:", int(lr_pred))
    st.write("Neural Network Prediction:", int(nn_pred))
