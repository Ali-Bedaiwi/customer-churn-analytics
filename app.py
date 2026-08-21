from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from pipeline import make_dataset, build_pipeline


MODEL = Path("churn_model.joblib")


st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Customer Churn Predictor")

st.write(
    "A machine-learning demo that estimates the probability "
    "that a customer may churn."
)

st.info(
    "This is a portfolio demonstration using a synthetic dataset."
)


@st.cache_resource
def load_model():
    if not MODEL.exists():
        with st.spinner("Training churn model..."):
            df = make_dataset()

            X = df.drop(columns="churn")
            y = df["churn"]

            model = build_pipeline()
            model.fit(X, y)

            joblib.dump(model, MODEL)

    return joblib.load(MODEL)


model = load_model()


st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    tenure = st.slider(
        "Tenure",
        min_value=1,
        max_value=72,
        value=12,
        help="How many months the customer has been with the company.",
    )

    spend = st.slider(
        "Monthly Spend",
        min_value=10,
        max_value=180,
        value=70,
        help="Estimated monthly customer spending.",
    )

with col2:
    tickets = st.slider(
        "Support Tickets",
        min_value=0,
        max_value=15,
        value=2,
        help="Number of recent support requests.",
    )

    contract_label = st.selectbox(
        "Contract Type",
        [
            "Monthly",
            "Annual",
            "Two-Year",
        ],
    )


contract_map = {
    "Monthly": "monthly",
    "Annual": "annual",
    "Two-Year": "two_year",
}

contract = contract_map[contract_label]


st.divider()


if st.button(
    "Predict Churn",
    type="primary",
    use_container_width=True,
):

    row = pd.DataFrame(
        [
            {
                "tenure_months": tenure,
                "monthly_spend": spend,
                "support_tickets": tickets,
                "contract": contract,
            }
        ]
    )

    probability = float(
        model.predict_proba(row)[0, 1]
    )

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Churn Probability",
        f"{probability:.1%}",
    )

    st.progress(probability)

    if probability >= 0.70:
        st.error("High churn risk")

    elif probability >= 0.40:
        st.warning("Moderate churn risk")

    else:
        st.success("Low churn risk")


    with st.expander("View Customer Data"):
        display_data = pd.DataFrame(
            {
                "Field": [
                    "Tenure",
                    "Monthly Spend",
                    "Support Tickets",
                    "Contract Type",
                ],
                "Value": [
                    f"{tenure} months",
                    spend,
                    tickets,
                    contract_label,
                ],
            }
        )

        st.dataframe(
            display_data,
            hide_index=True,
            use_container_width=True,
        )


st.divider()

st.caption(
    "Built with Python, scikit-learn, pandas and Streamlit"
)