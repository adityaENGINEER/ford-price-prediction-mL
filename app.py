import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Ford Car Price Predictor", page_icon="🚗", layout="centered")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("ford.csv")
    df.columns = df.columns.str.strip()
    return df


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.drop("price", axis=1)
    y = df["price"]

    categorical_cols = ["model", "transmission", "fuelType"]
    numerical_cols = ["year", "mileage", "tax", "mpg", "engineSize"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numerical_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.33, random_state=42
    )
    pipeline.fit(X_train, y_train)
    r2 = r2_score(y_test, pipeline.predict(X_test))
    return pipeline, r2


df = load_data()
model, r2 = train_model(df)

st.title("🚗 Ford Car Price Prediction")
st.write("Predict the estimated price of a used Ford car based on its specifications.")
st.caption(f"Model: Linear Regression | Test R² Score: {r2:.2f}")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        car_model = st.selectbox("Model", sorted(df["model"].unique()))
        year = st.number_input(
            "Year",
            min_value=int(df["year"].min()),
            max_value=int(df["year"].max()),
            value=int(df["year"].median()),
            step=1,
        )
        transmission = st.selectbox(
            "Transmission", sorted(df["transmission"].unique())
        )
        fuel_type = st.selectbox("Fuel Type", sorted(df["fuelType"].unique()))

    with col2:
        mileage = st.number_input(
            "Mileage",
            min_value=0,
            max_value=int(df["mileage"].max()),
            value=int(df["mileage"].median()),
            step=500,
        )
        tax = st.number_input(
            "Road Tax (£)",
            min_value=0,
            max_value=int(df["tax"].max()),
            value=int(df["tax"].median()),
            step=5,
        )
        mpg = st.number_input(
            "MPG",
            min_value=float(df["mpg"].min()),
            max_value=float(df["mpg"].max()),
            value=float(round(df["mpg"].median(), 1)),
            step=0.5,
        )
        engine_size = st.number_input(
            "Engine Size (L)",
            min_value=float(df["engineSize"].min()),
            max_value=float(df["engineSize"].max()),
            value=float(round(df["engineSize"].median(), 1)),
            step=0.1,
        )

    submitted = st.form_submit_button("Predict Price", use_container_width=True)

if submitted:
    input_df = pd.DataFrame(
        [
            {
                "model": car_model,
                "year": year,
                "transmission": transmission,
                "mileage": mileage,
                "fuelType": fuel_type,
                "tax": tax,
                "mpg": mpg,
                "engineSize": engine_size,
            }
        ]
    )
    prediction = model.predict(input_df)[0]
    predicted_price = max(0, int(round(prediction)))
    st.success(f"Estimated Price: **£{predicted_price:,}**")
