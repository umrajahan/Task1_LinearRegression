import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
housing = fetch_california_housing()

df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

df["Price"] = housing.target

# Prepare data
X = df.drop("Price", axis=1)
y = df["Price"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Page settings
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.write("Enter the details below and click Predict.")

# Input fields
col1, col2 = st.columns(2)

with col1:
    MedInc = st.number_input("Median Income", value=5.0)
    HouseAge = st.number_input("House Age", value=20.0)
    AveRooms = st.number_input("Average Rooms", value=5.0)
    AveBedrms = st.number_input("Average Bedrooms", value=1.0)

with col2:
    Population = st.number_input("Population", value=1000.0)
    AveOccup = st.number_input("Average Occupancy", value=3.0)
    Latitude = st.number_input("Latitude", value=34.0)
    Longitude = st.number_input("Longitude", value=-118.0)

# Prediction button
if st.button("Predict Price"):
    input_data = [[
        MedInc,
        HouseAge,
        AveRooms,
        AveBedrms,
        Population,
        AveOccup,
        Latitude,
        Longitude
    ]]

    prediction = model.predict(input_data)

    st.success(
        f"Predicted House Price: ${prediction[0]*100000:,.2f}"
    )