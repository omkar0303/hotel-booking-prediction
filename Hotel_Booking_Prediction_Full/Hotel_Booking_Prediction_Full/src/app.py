import streamlit as st

from predict import MODEL_PATH, predict_booking


st.set_page_config(page_title="Hotel Booking Prediction", layout="centered")

st.title("Hotel Booking Prediction")
st.write("Enter booking details to estimate whether a reservation may be canceled.")

if not MODEL_PATH.exists():
    st.info("Model file not found yet. The app will train a starter model on first prediction.")

with st.form("booking_form"):
    left, right = st.columns(2)

    with left:
        hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
        lead_time = st.number_input("Lead time", min_value=0, max_value=800, value=60)
        arrival_date_month = st.selectbox(
            "Arrival month",
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ],
        )
        stays_in_weekend_nights = st.number_input(
            "Weekend nights", min_value=0, max_value=20, value=1
        )
        stays_in_week_nights = st.number_input(
            "Week nights", min_value=0, max_value=50, value=2
        )
        adults = st.number_input("Adults", min_value=1, max_value=10, value=2)
        children = st.number_input("Children", min_value=0, max_value=10, value=0)
        babies = st.number_input("Babies", min_value=0, max_value=5, value=0)
        meal = st.selectbox("Meal", ["BB", "FB", "HB", "SC", "Undefined"])

    with right:
        market_segment = st.selectbox(
            "Market segment",
            ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Groups"],
        )
        distribution_channel = st.selectbox(
            "Distribution channel", ["Direct", "TA/TO", "Corporate", "GDS"]
        )
        reserved_room_type = st.selectbox("Reserved room type", list("ABCDEFGH"))
        deposit_type = st.selectbox(
            "Deposit type", ["No Deposit", "Non Refund", "Refundable"]
        )
        customer_type = st.selectbox(
            "Customer type", ["Transient", "Contract", "Transient-Party", "Group"]
        )
        adr = st.number_input("Average daily rate", min_value=0.0, value=100.0)
        required_car_parking_spaces = st.number_input(
            "Parking spaces", min_value=0, max_value=5, value=0
        )
        total_of_special_requests = st.number_input(
            "Special requests", min_value=0, max_value=10, value=1
        )

    submitted = st.form_submit_button("Predict booking status", type="primary")

if submitted:
    booking = {
        "hotel": hotel,
        "lead_time": lead_time,
        "arrival_date_month": arrival_date_month,
        "stays_in_weekend_nights": stays_in_weekend_nights,
        "stays_in_week_nights": stays_in_week_nights,
        "adults": adults,
        "children": children,
        "babies": babies,
        "meal": meal,
        "market_segment": market_segment,
        "distribution_channel": distribution_channel,
        "reserved_room_type": reserved_room_type,
        "deposit_type": deposit_type,
        "customer_type": customer_type,
        "adr": adr,
        "required_car_parking_spaces": required_car_parking_spaces,
        "total_of_special_requests": total_of_special_requests,
    }

    try:
        result = predict_booking(booking)
        probability = result["cancel_probability"]

        if result["prediction"] == 1:
            st.error("Prediction: Booking may be canceled")
        else:
            st.success("Prediction: Booking is likely to stay confirmed")

        if probability is not None:
            st.metric("Cancellation probability", f"{probability:.1%}")
    except FileNotFoundError as error:
        st.error(str(error))
