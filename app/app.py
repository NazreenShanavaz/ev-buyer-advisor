
import streamlit as st
from src.pipeline import evaluate_listing_text

st.set_page_config(
    page_title="EV Buyer Advisor",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 EV Buyer Advisor")

st.write(
    "Understand the price. Evaluate the deal. "
    "Buy your next EV with confidence."
)

st.divider()

st.subheader("Enter EV Listing Details")

listing_text = st.text_area(
    "Paste the vehicle listing",
    placeholder=(
        "Example: 2023 Tesla Model 3 Long Range AWD, "
        "32,000 miles, asking price $27,500."
    ),
    height=150
)

analyze_button = st.button(
    "Analyze EV",
    type="primary",
    use_container_width=True
)

if analyze_button:
    if not listing_text.strip():
        st.warning("Please paste a vehicle listing first.")
    else:
        try:
            with st.spinner("Analyzing your EV listing..."):
                result = evaluate_listing_text(listing_text)

            st.success("Analysis completed!")

            st.subheader("Vehicle Details")
            st.json(result["vehicle_details"])

            st.subheader("Price Evaluation")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Predicted Fair Price",
                    f"${result['predicted_price']:,.0f}"
                )

            with col2:
                st.metric(
                    "Lower Price Estimate",
                    f"${result['lower_bound']:,.0f}"
                )

            with col3:
                st.metric(
                    "Upper Price Estimate",
                    f"${result['upper_bound']:,.0f}"
                )

            verdict = result["verdict"]

            if verdict == "Fair Price":
                st.success(f"Verdict: {verdict}")
            elif verdict == "Potential Deal":
                st.warning(f"Verdict: {verdict}")
            else:
                st.error(f"Verdict: {verdict}")

            st.write(result["message"])

            st.divider()

            st.subheader("Why is this the predicted price?")

            explanation = result["explanation"]

            st.write(
                "The model examines vehicle characteristics "
                "to understand what influences the estimated price."
            )

            st.metric(
                "Model baseline price",
                f"${explanation['base_value']:,.0f}"
            )

            st.subheader("Price Drivers")

            buyer_explanation = explanation["buyer_explanation"]

            st.dataframe(
                buyer_explanation,
                use_container_width=True,
                hide_index=True
            )


        except Exception as e:
            st.error(f"Analysis failed: {e}")
