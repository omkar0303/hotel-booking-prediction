# Hotel Booking Prediction

This project predicts whether a hotel booking is likely to be canceled. It uses
Pandas, scikit-learn, Joblib, and Streamlit.

## Project structure

```text
Hotel_Booking_Prediction_Full/
|-- .streamlit/
|   `-- config.toml
|-- .vscode/
|   |-- launch.json
|   |-- settings.json
|   `-- tasks.json
|-- data/
|   `-- hotel_bookings.csv
|-- models/
|   `-- hotel_booking_model.pkl
|-- src/
|   |-- app.py
|   |-- predict.py
|   `-- train_model.py
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Setup in VS Code

Open this folder in VS Code, then run these commands in the terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Train the model

Place your dataset at:

```text
data/hotel_bookings.csv
```

Then run:

```powershell
python src\train_model.py
```

If the CSV file is missing, the training script creates a small sample dataset so
the project still runs for demonstration.

The trained model is saved to:

```text
models/hotel_booking_model.pkl
```

## Run the app

```powershell
python -m streamlit run src\app.py
```

VS Code also includes these run configurations:

- Train hotel booking model
- Run sample prediction
- Run Streamlit app

## Dataset columns

The training CSV should include these columns:

```text
hotel
lead_time
arrival_date_month
stays_in_weekend_nights
stays_in_week_nights
adults
children
babies
meal
market_segment
distribution_channel
reserved_room_type
deposit_type
customer_type
adr
required_car_parking_spaces
total_of_special_requests
is_canceled
```

`is_canceled` must be `0` for not canceled and `1` for canceled.
