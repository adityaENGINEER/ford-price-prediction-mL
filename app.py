import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Ford Car Price Predictor",
    page_icon="🚗",
    layout="wide",
)

# Custom CSS for animated car background + glassmorphic Ford-inspired UI
st.markdown(
    """
    <style>
    @keyframes kenBurns {
        0% {
            transform: scale(1) translate(0, 0);
        }
        50% {
            transform: scale(1.1) translate(-1.5%, -1%);
        }
        100% {
            transform: scale(1) translate(0, 0);
        }
    }
    .stApp {
        background: transparent;
    }
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        z-index: -2;
        background-image: url("https://images.unsplash.com/photo-1584345604476-8ec5e12e42dd?auto=format&fit=crop&w=1920&q=80");
        background-size: cover;
        background-position: center;
        animation: kenBurns 28s ease-in-out infinite;
        will-change: transform;
    }
    .stApp::after {
        content: "";
        position: fixed;
        inset: 0;
        z-index: -1;
        background: linear-gradient(135deg, rgba(6, 14, 30, 0.84) 0%, rgba(10, 25, 55, 0.76) 100%);
        backdrop-filter: blur(3px);
    }
    .block-container {
        background: rgba(12, 22, 42, 0.58);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 20px;
        padding: 2rem 2.5rem !important;
        margin-top: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 16px 40px rgba(0, 0, 0, 0.45);
    }
    .hero-banner {
        background: linear-gradient(135deg, rgba(0, 31, 77, 0.9) 0%, rgba(0, 87, 184, 0.85) 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.92;
    }
    .prediction-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.12) 0%, rgba(0, 102, 204, 0.22) 100%);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-left: 6px solid #38bdf8;
        border-radius: 14px;
        padding: 1.8rem;
        text-align: center;
        margin-top: 0.5rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }
    .prediction-label {
        font-size: 0.95rem;
        font-weight: 600;
        color: #7dd3fc;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 0.4rem;
    }
    .prediction-value {
        font-size: 2.8rem;
        font-weight: 800;
        color: #ffffff;
        margin: 0.2rem 0;
    }
    .prediction-sub {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin-top: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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

# Hero Header
st.markdown(
    """
    <div class="hero-banner">
        <h1>🚗 Ford Car Price Predictor</h1>
        <p>Instant used Ford car valuation powered by Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Dataset Records", f"{len(df):,}")
k2.metric("Ford Models", f"{df['model'].nunique()}")
k3.metric("Model Accuracy (R²)", f"{r2 * 100:.1f}%")
k4.metric("Avg. Market Price", f"£{int(df['price'].mean()):,}")

st.divider()

# Main Layout: Left = Inputs, Right = Prediction Result
left_col, right_col = st.columns([1.35, 1], gap="large")

with left_col:
    st.subheader("🔧 Car Specifications")
    c1, c2 = st.columns(2)

    with c1:
        car_model = st.selectbox("Model", sorted(df["model"].unique()))
        transmission = st.selectbox(
            "Transmission", sorted(df["transmission"].unique())
        )
        fuel_type = st.selectbox("Fuel Type", sorted(df["fuelType"].unique()))
        year = st.slider(
            "Registration Year",
            min_value=int(df["year"].min()),
            max_value=int(df["year"].max()),
            value=int(df["year"].median()),
        )

    with c2:
        mileage = st.slider(
            "Mileage (miles)",
            min_value=0,
            max_value=int(df["mileage"].max()),
            value=int(df["mileage"].median()),
            step=500,
        )
        tax = st.slider(
            "Annual Road Tax (£)",
            min_value=0,
            max_value=int(df["tax"].max()),
            value=int(df["tax"].median()),
            step=5,
        )
        mpg = st.slider(
            "Fuel Economy (MPG)",
            min_value=float(df["mpg"].min()),
            max_value=float(df["mpg"].max()),
            value=float(round(df["mpg"].median(), 1)),
            step=0.5,
        )
        engine_size = st.slider(
            "Engine Size (L)",
            min_value=float(df["engineSize"].min()),
            max_value=float(df["engineSize"].max()),
            value=float(round(df["engineSize"].median(), 1)),
            step=0.1,
        )

with right_col:
    st.subheader("💰 Estimated Valuation")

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
    gbp_to_inr = 107
    predicted_inr = predicted_price * gbp_to_inr
    predicted_lakhs = predicted_inr / 100000

    model_avg = int(df[df["model"] == car_model]["price"].mean())
    diff = predicted_price - model_avg
    diff_text = (
        f"+£{diff:,} above" if diff >= 0 else f"-£{abs(diff):,} below"
    )

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-label">Predicted Market Price</div>
            <div class="prediction-value">£{predicted_price:,}</div>
            <div class="prediction-value" style="font-size: 1.8rem; color: #38bdf8;">
                ₹{predicted_inr:,} ({predicted_lakhs:.2f} Lakhs)
            </div>
            <div class="prediction-sub">
                {diff_text} the average <b>{car_model.strip()}</b> price (£{model_avg:,}) • 1 GBP ≈ ₹{gbp_to_inr}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.info(
        f"**Selected Summary:** {year} Ford {car_model.strip()} • {transmission} • {fuel_type} • {mileage:,} mi • {engine_size}L"
    )

# Market Insights Section
with st.expander("📊 Explore Ford Market Insights"):
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.caption("Average Price by Top 10 Models (£)")
        top_models = (
            df.groupby("model")["price"]
            .mean()
            .sort_values(ascending=False)
            .head(10)
        )
        st.bar_chart(top_models)
    with chart_col2:
        st.caption("Average Price Trend by Year (£)")
        yearly_avg = df.groupby("year")["price"].mean()
        st.line_chart(yearly_avg)
