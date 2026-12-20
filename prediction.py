
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# CONFIGURATION
# ==========================================

FILE_PATH = "train.csv"
MODEL_PATH = "taxi_fare_model.pkl"

CHUNK_SIZE = 200_000
SAMPLE_PER_CHUNK = 500
MAX_SAMPLE = 50_000

FEATURES = [
    "distance_km",
    "passenger_count",
    "hour"
]

# ==========================================
# LOAD DATASET
# ==========================================

def load_dataset():

    print("\nLoading taxi dataset...")

    columns = [
        "fare_amount",
        "pickup_datetime",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "passenger_count"
    ]

    samples = []

    for chunk in pd.read_csv(
        FILE_PATH,
        usecols=columns,
        chunksize=CHUNK_SIZE
    ):

        sample = chunk.sample(
            n=min(SAMPLE_PER_CHUNK, len(chunk)),
            random_state=42
        )

        samples.append(sample)

        print("Processed a CSV chunk...")

    df = pd.concat(samples, ignore_index=True)

    # Limit training sample size
    if len(df) > MAX_SAMPLE:

        df = df.sample(
            n=MAX_SAMPLE,
            random_state=42
        )

    print("\nSampled dataset shape:", df.shape)

    return df


# ==========================================
# DATA CLEANING
# ==========================================

def clean_dataset(df):

    print("\nCleaning dataset...")

    df = df.copy()

    numeric_columns = [
        "fare_amount",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "passenger_count"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"],
        errors="coerce"
    )

    df = df.dropna()

    # Remove invalid fares and passenger counts
    df = df[
        df["fare_amount"].between(2.5, 200)
    ]

    df = df[
        df["passenger_count"].between(1, 6)
    ]

    # Keep valid NYC coordinates
    df = df[
        df["pickup_longitude"].between(-74.3, -73.6) &
        df["dropoff_longitude"].between(-74.3, -73.6) &
        df["pickup_latitude"].between(40.4, 41.0) &
        df["dropoff_latitude"].between(40.4, 41.0)
    ]

    # Extract pickup hour
    df["hour"] = df["pickup_datetime"].dt.hour

    # ======================================
    # CALCULATE DISTANCE
    # ======================================

    lon1 = np.radians(df["pickup_longitude"])
    lat1 = np.radians(df["pickup_latitude"])

    lon2 = np.radians(df["dropoff_longitude"])
    lat2 = np.radians(df["dropoff_latitude"])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat / 2) ** 2 +
        np.cos(lat1) *
        np.cos(lat2) *
        np.sin(dlon / 2) ** 2
    )

    df["distance_km"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    # Remove unrealistic journeys
    df = df[
        df["distance_km"].between(0.01, 100)
    ]

    print("Records after cleaning:", len(df))

    return df


# ==========================================
# TRAIN LINEAR REGRESSION MODEL
# ==========================================

def train_model(df):

    print("\nPreparing training data...")

    X = df[FEATURES]

    y = df["fare_amount"]

    # Split into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Create Linear Regression model
    model = LinearRegression()

    print("\nTraining Linear Regression...")

    model.fit(X_train, y_train)

    print("Training completed!")

    return model, X_test, y_test


# ==========================================
# EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_test, y_test):

    print("\nMODEL EVALUATION")

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nMean Absolute Error (MAE):", round(mae, 2))

    print("Root Mean Squared Error (RMSE):", round(rmse, 2))

    print("R2 Score:", round(r2, 4))

    print("\nExample predictions:")

    comparison = pd.DataFrame({
        "Actual Fare": y_test.iloc[:10].values,
        "Predicted Fare": predictions[:10]
    })

    print(comparison.round(2).to_string(index=False))


# ==========================================
# SAVE TRAINED MODEL
# ==========================================

def save_model(model):

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")
    print("File:", MODEL_PATH)


# ==========================================
# PREDICT NEW TAXI FARE
# ==========================================

def predict_fare(model):

    print("\n================================")
    print("       TAXI FARE PREDICTION")
    print("================================")

    try:

        pickup_longitude = float(
            input("Pickup longitude: ")
        )

        pickup_latitude = float(
            input("Pickup latitude: ")
        )

        dropoff_longitude = float(
            input("Dropoff longitude: ")
        )

        dropoff_latitude = float(
            input("Dropoff latitude: ")
        )

        passenger_count = int(
            input("Passenger count: ")
        )

        hour = int(
            input("Pickup hour (0-23): ")
        )

        # Validate inputs
        if not (
            -74.3 <= pickup_longitude <= -73.6 and
            -74.3 <= dropoff_longitude <= -73.6 and
            40.4 <= pickup_latitude <= 41.0 and
            40.4 <= dropoff_latitude <= 41.0
        ):

            print("Please enter valid NYC coordinates.")
            return

        if not 1 <= passenger_count <= 6:

            print("Passenger count must be between 1 and 6.")
            return

        if not 0 <= hour <= 23:

            print("Hour must be between 0 and 23.")
            return

        # Calculate journey distance
        lon1 = np.radians(pickup_longitude)
        lat1 = np.radians(pickup_latitude)

        lon2 = np.radians(dropoff_longitude)
        lat2 = np.radians(dropoff_latitude)

        dlon = lon2 - lon1
        dlat = lat2 - lat1

        a = (
            np.sin(dlat / 2) ** 2 +
            np.cos(lat1) *
            np.cos(lat2) *
            np.sin(dlon / 2) ** 2
        )

        distance = (
            6371 * 2 * np.arcsin(np.sqrt(a))
        )

        if not 0.01 <= distance <= 100:

            print("Journey distance is outside the supported range.")
            return

        # Prepare input for model
        new_trip = pd.DataFrame(
            [[distance, passenger_count, hour]],
            columns=FEATURES
        )

        # Predict fare
        prediction = model.predict(new_trip)[0]

        print("\n================================")
        print("         PREDICTION RESULT")
        print("================================")

        print("Journey distance:", round(distance, 2), "km")

        print("Passenger count:", passenger_count)

        print("Pickup hour:", hour)

        print("Predicted taxi fare: $", round(prediction, 2))

        print("================================")

    except ValueError:

        print("Invalid input! Please enter numeric values.")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("\n")
    print("=" * 45)
    print("     NYC TAXI FARE PREDICTION SYSTEM")
    print("        LINEAR REGRESSION")
    print("=" * 45)

    if not os.path.exists(FILE_PATH):

        print("\nERROR: train.csv not found!")

        return

    # Load and clean data
    df = load_dataset()

    df = clean_dataset(df)

    if len(df) < 10:

        print("Not enough valid records to train.")
        return

    # Train model
    model, X_test, y_test = train_model(df)

    # Evaluate model
    evaluate_model(model, X_test, y_test)

    # Save model
    save_model(model)

    # Prediction menu
    while True:

        print("\n")
        print("=" * 45)
        print("          PREDICTION MENU")
        print("=" * 45)

        print("1. Predict Taxi Fare")
        print("2. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":

            predict_fare(model)

        elif choice == "2":

            print("\nThank you for using the system!")

            break

        else:

            print("\nInvalid choice!")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
