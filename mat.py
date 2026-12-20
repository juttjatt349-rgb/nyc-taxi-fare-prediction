
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Configuration
FILE_PATH = "train.csv"
OUTPUT_DIR = "matplotlib_outputs"
CHUNK_SIZE = 200_000
SAMPLE_PER_CHUNK = 500
MAX_SAMPLE = 50_000

os.makedirs(OUTPUT_DIR, exist_ok=True)
plt.style.use("ggplot")


# Load dataset in chunks
def load_dataset():
    print("\nLoading dataset...")

    samples = []
    total = 0

    for chunk in pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE):
        sample = chunk.sample(
            n=min(SAMPLE_PER_CHUNK, len(chunk)),
            random_state=42
        )

        samples.append(sample)
        total += len(sample)

        if total >= MAX_SAMPLE:
            break

    df = pd.concat(samples, ignore_index=True)

    print("Loaded records:", len(df))
    return df


# Clean dataset
def clean_dataset(df):
    df = df.copy()

    df["pickup_datetime"] = pd.to_datetime(
        df["pickup_datetime"],
        errors="coerce"
    )

    numeric = [
        "fare_amount",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "passenger_count"
    ]

    df[numeric] = df[numeric].apply(
        pd.to_numeric,
        errors="coerce"
    )

    df = df.dropna(
        subset=numeric + ["pickup_datetime"]
    )

    df = df[
        (df["fare_amount"].between(2.5, 200)) &
        (df["passenger_count"].between(1, 6)) &
        (df["pickup_longitude"].between(-74.3, -73.6)) &
        (df["dropoff_longitude"].between(-74.3, -73.6)) &
        (df["pickup_latitude"].between(40.4, 41.0)) &
        (df["dropoff_latitude"].between(40.4, 41.0))
    ]

    df["hour"] = df["pickup_datetime"].dt.hour
    df["day"] = df["pickup_datetime"].dt.day
    df["month"] = df["pickup_datetime"].dt.month
    df["year"] = df["pickup_datetime"].dt.year

    # Calculate distance using Haversine formula
    lon1 = np.radians(df["pickup_longitude"])
    lat1 = np.radians(df["pickup_latitude"])
    lon2 = np.radians(df["dropoff_longitude"])
    lat2 = np.radians(df["dropoff_latitude"])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = (
        np.sin(dlat / 2) ** 2 +
        np.cos(lat1) * np.cos(lat2) *
        np.sin(dlon / 2) ** 2
    )

    df["distance_km"] = (
        6371 * 2 * np.arcsin(np.sqrt(a))
    )

    df = df[df["distance_km"].between(0.01, 100)]

    print("Cleaned records:", len(df))
    return df


# Save visualization
def save_plot(name):
    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        name + ".png"
    )

    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("Saved:", path)

    plt.show()
    plt.close()

# =====================================================
# 1. LINE PLOT
# =====================================================

def line_plot(df):

    data = df.groupby("hour")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.plot(
        data.index,
        data.values,
        marker="o",
        color="blue",
        linewidth=2,
        label="Average Fare"
    )

    plt.title("Average Taxi Fare by Hour")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")
    plt.legend()
    plt.grid(True)

    save_plot("01_line_plot")


# =====================================================
# 2. BAR CHART
# =====================================================

def bar_chart(df):

    data = df.groupby("passenger_count")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.bar(
        data.index,
        data.values,
        color="skyblue",
        edgecolor="black",
        width=0.6
    )

    plt.title("Average Fare by Passenger Count")
    plt.xlabel("Passenger Count")
    plt.ylabel("Average Fare ($)")

    save_plot("02_bar_chart")


# =====================================================
# 3. HORIZONTAL BAR CHART
# =====================================================

def horizontal_bar(df):

    data = df.groupby("passenger_count")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.barh(
        data.index.astype(str),
        data.values,
        color="orange"
    )

    plt.title("Horizontal Bar Chart")
    plt.xlabel("Average Fare ($)")
    plt.ylabel("Passenger Count")

    save_plot("03_horizontal_bar")


# =====================================================
# 4. SCATTER PLOT
# =====================================================

def scatter_plot(df):

    plt.figure(figsize=(10, 5))

    scatter = plt.scatter(
        df["distance_km"],
        df["fare_amount"],
        c=df["passenger_count"],
        cmap="viridis",
        alpha=0.5,
        s=20
    )

    plt.colorbar(scatter, label="Passenger Count")

    plt.title("Distance vs Taxi Fare")
    plt.xlabel("Distance (km)")
    plt.ylabel("Fare ($)")

    save_plot("04_scatter_plot")


# =====================================================
# 5. HISTOGRAM
# =====================================================

def histogram(df):

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["fare_amount"],
        bins=30,
        color="green",
        edgecolor="black",
        alpha=0.8
    )

    plt.title("Distribution of Taxi Fares")
    plt.xlabel("Fare ($)")
    plt.ylabel("Frequency")

    save_plot("05_histogram")


# =====================================================
# 6. PIE CHART
# =====================================================

def pie_chart(df):

    data = df["passenger_count"].value_counts().sort_index()

    plt.figure(figsize=(8, 8))

    plt.pie(
        data.values,
        labels=data.index,
        autopct="%1.1f%%",
        startangle=90,
        shadow=True,
        explode=[0.05] * len(data)
    )

    plt.title("Passenger Count Distribution")

    save_plot("06_pie_chart")


# =====================================================
# 7. BOX PLOT
# =====================================================

def box_plot(df):

    plt.figure(figsize=(9, 5))

    plt.boxplot(
        df["fare_amount"],
        patch_artist=True,
        boxprops=dict(facecolor="lightblue"),
        medianprops=dict(color="red", linewidth=2),
        whiskerprops=dict(color="black"),
        capprops=dict(color="black")
    )

    plt.title("Taxi Fare Box Plot")
    plt.ylabel("Fare ($)")
    plt.xticks([1], ["Taxi Fare"])

    save_plot("07_box_plot")

# =====================================================
# 8. VIOLIN PLOT
# =====================================================

def violin_plot(df):

    groups = [
        df.loc[
            df["passenger_count"] == n,
            "fare_amount"
        ].values
        for n in sorted(df["passenger_count"].unique())
    ]

    labels = sorted(df["passenger_count"].unique())

    plt.figure(figsize=(10, 5))

    plt.violinplot(
        groups,
        showmeans=True,
        showmedians=True
    )

    plt.xticks(
        range(1, len(labels) + 1),
        labels
    )

    plt.title("Fare Distribution by Passenger Count")
    plt.xlabel("Passengers")
    plt.ylabel("Fare ($)")

    save_plot("08_violin_plot")


# =====================================================
# 9. AREA PLOT
# =====================================================

def area_plot(df):

    data = df.groupby("hour")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.fill_between(
        data.index,
        data.values,
        color="purple",
        alpha=0.4
    )

    plt.plot(
        data.index,
        data.values,
        color="purple"
    )

    plt.title("Average Fare Area Plot")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")

    save_plot("09_area_plot")


# =====================================================
# 10. STEP PLOT
# =====================================================

def step_plot(df):

    data = df.groupby("hour")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.step(
        data.index,
        data.values,
        where="mid",
        color="red",
        linewidth=2
    )

    plt.title("Step Plot of Average Fare")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")

    save_plot("10_step_plot")


# =====================================================
# 11. STEM PLOT
# =====================================================

def stem_plot(df):

    data = df.groupby("hour")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.stem(
        data.index,
        data.values,
        linefmt="green",
        markerfmt="go",
        basefmt="black"
    )

    plt.title("Stem Plot of Average Fare")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")

    save_plot("11_stem_plot")


# =====================================================
# 12. STACK PLOT
# =====================================================

def stack_plot(df):

    data = df.groupby(
        ["hour", "passenger_count"]
    ).size().unstack(fill_value=0)

    data = data.reindex(range(24), fill_value=0)

    plt.figure(figsize=(12, 6))

    plt.stackplot(
        data.index,
        *[data[col].values for col in data.columns],
        labels=data.columns.astype(str),
        alpha=0.8
    )

    plt.title("Taxi Trips by Hour and Passenger Count")
    plt.xlabel("Hour")
    plt.ylabel("Number of Trips")
    plt.legend(title="Passengers")

    save_plot("12_stack_plot")


# =====================================================
# 13. ERROR BAR PLOT
# =====================================================

def error_bar(df):

    grouped = df.groupby("hour")["fare_amount"]

    means = grouped.mean()
    errors = grouped.sem()

    plt.figure(figsize=(10, 5))

    plt.errorbar(
        means.index,
        means.values,
        yerr=errors.values,
        fmt="o-",
        color="blue",
        capsize=5,
        ecolor="red"
    )

    plt.title("Average Fare with Standard Error")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")

    save_plot("13_error_bar")


# =====================================================
# 14. HEATMAP
# =====================================================

def heatmap(df):

    columns = [
        "fare_amount",
        "distance_km",
        "passenger_count",
        "pickup_latitude",
        "pickup_longitude"
    ]

    corr = df[columns].corr()

    plt.figure(figsize=(10, 8))

    plt.imshow(
        corr,
        cmap="coolwarm",
        interpolation="nearest",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Correlation")

    plt.xticks(
        range(len(columns)),
        columns,
        rotation=45
    )

    plt.yticks(
        range(len(columns)),
        columns
    )

    for i in range(len(columns)):
        for j in range(len(columns)):

            plt.text(
                j,
                i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                color="black"
            )

    plt.title("Taxi Dataset Correlation Heatmap")

    save_plot("14_heatmap")


# =====================================================
# 15. 2D HISTOGRAM
# =====================================================

def histogram_2d(df):

    plt.figure(figsize=(10, 6))

    plt.hist2d(
        df["distance_km"],
        df["fare_amount"],
        bins=40,
        cmap="inferno"
    )

    plt.colorbar(label="Frequency")

    plt.title("2D Histogram: Distance vs Fare")
    plt.xlabel("Distance (km)")
    plt.ylabel("Fare ($)")

    save_plot("15_histogram_2d")


# =====================================================
# 16. GEOGRAPHICAL SCATTER PLOT
# =====================================================

def geographical_plot(df):

    plt.figure(figsize=(10, 8))

    plt.scatter(
        df["pickup_longitude"],
        df["pickup_latitude"],
        s=5,
        alpha=0.4,
        color="blue",
        label="Pickup"
    )

    plt.scatter(
        df["dropoff_longitude"],
        df["dropoff_latitude"],
        s=5,
        alpha=0.4,
        color="red",
        label="Dropoff"
    )

    plt.title("NYC Taxi Pickup and Dropoff Locations")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.legend()
    plt.axis("equal")

    save_plot("16_geographical_plot")


# =====================================================
# 17. SUBPLOTS
# =====================================================

def subplot_demo(df):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    # First subplot
    axes[0, 0].hist(
        df["fare_amount"],
        bins=30,
        color="green"
    )

    axes[0, 0].set_title("Fare Distribution")

    # Second subplot
    axes[0, 1].scatter(
        df["distance_km"],
        df["fare_amount"],
        alpha=0.3
    )

    axes[0, 1].set_title("Distance vs Fare")

    # Third subplot
    counts = df["passenger_count"].value_counts().sort_index()

    axes[1, 0].bar(
        counts.index,
        counts.values,
        color="orange"
    )

    axes[1, 0].set_title("Passenger Counts")

    # Fourth subplot
    hourly = df.groupby("hour")["fare_amount"].mean()

    axes[1, 1].plot(
        hourly.index,
        hourly.values,
        marker="o",
        color="blue"
    )

    axes[1, 1].set_title("Hourly Average Fare")

    fig.suptitle("NYC Taxi Visualization Dashboard")

    plt.tight_layout()

    save_plot("17_subplots")


# =====================================================
# 18. 3D SCATTER PLOT
# =====================================================

def three_d_plot(df):

    data = df.sample(
        min(1000, len(df)),
        random_state=42
    )

    fig = plt.figure(figsize=(10, 8))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    points = ax.scatter(
        data["pickup_longitude"],
        data["pickup_latitude"],
        data["fare_amount"],
        c=data["fare_amount"],
        cmap="viridis"
    )

    ax.set_title("3D Taxi Fare Visualization")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_zlabel("Fare ($)")

    fig.colorbar(
        points,
        ax=ax,
        label="Fare ($)"
    )

    save_plot("18_3d_plot")


# =====================================================
# 19. ANNOTATION PLOT
# =====================================================

def annotation_plot(df):

    data = df.groupby("hour")["fare_amount"].mean()

    plt.figure(figsize=(10, 5))

    plt.plot(
        data.index,
        data.values,
        marker="o",
        color="blue"
    )

    max_hour = data.idxmax()
    max_fare = data.max()

    plt.annotate(
        "Highest average fare",
        xy=(max_hour, max_fare),
        xytext=(max_hour - 5, max_fare + 1),
        arrowprops=dict(
            arrowstyle="->",
            color="black"
        )
    )

    plt.title("Fare Plot with Annotation")
    plt.xlabel("Hour")
    plt.ylabel("Average Fare ($)")

    save_plot("19_annotation_plot")


# =====================================================
# 20. CUSTOMIZATION DEMO
# =====================================================

def customization_demo(df):

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["distance_km"].head(100),
        df["fare_amount"].head(100),
        color="darkgreen",
        marker="o",
        linestyle="--",
        linewidth=2,
        markersize=5,
        label="Taxi Trips"
    )

    plt.title(
        "Customized Matplotlib Plot",
        fontsize=16,
        color="darkblue"
    )

    plt.xlabel("Distance (km)", fontsize=12)
    plt.ylabel("Fare ($)", fontsize=12)

    plt.legend()
    plt.grid(
        True,
        linestyle=":",
        alpha=0.7
    )

    save_plot("20_customization")

# =====================================================
# MATPLOTLIB FUNCTION MENU
# =====================================================

FUNCTIONS = {

    1: ("Line Plot", line_plot),

    2: ("Bar Chart", bar_chart),

    3: ("Horizontal Bar Chart", horizontal_bar),

    4: ("Scatter Plot", scatter_plot),

    5: ("Histogram", histogram),

    6: ("Pie Chart", pie_chart),

    7: ("Box Plot", box_plot),

    8: ("Violin Plot", violin_plot),

    9: ("Area Plot", area_plot),

    10: ("Step Plot", step_plot),

    11: ("Stem Plot", stem_plot),

    12: ("Stack Plot", stack_plot),

    13: ("Error Bar Plot", error_bar),

    14: ("Heatmap", heatmap),

    15: ("2D Histogram", histogram_2d),

    16: ("Geographical Plot", geographical_plot),

    17: ("Subplots Dashboard", subplot_demo),

    18: ("3D Scatter Plot", three_d_plot),

    19: ("Annotation Plot", annotation_plot),

    20: ("Customization Demo", customization_demo)

}


# =====================================================
# DISPLAY MENU
# =====================================================

def show_menu():

    print("\n")

    print("=" * 60)

    print("          MATPLOTLIB VISUALIZATION SYSTEM")

    print("              NYC TAXI FARE DATASET")

    print("=" * 60)

    print("\nBASIC VISUALIZATIONS\n")

    for number, (name, function) in FUNCTIONS.items():

        if number <= 7:

            print(f"{number:2}. {name}")

    print("\nADVANCED VISUALIZATIONS\n")

    for number, (name, function) in FUNCTIONS.items():

        if number > 7:

            print(f"{number:2}. {name}")

    print("\nOTHER OPTIONS\n")

    print("21. Generate ALL visualizations")

    print("22. Show dataset information")

    print("23. Show statistical summary")

    print(" 0. Exit")

    print("\n" + "=" * 60)


# =====================================================
# DATASET INFORMATION
# =====================================================

def dataset_information(df):

    print("\nDATASET INFORMATION")

    print("-" * 40)

    print("Total sampled records:", len(df))

    print("\nColumns:")

    for column in df.columns:

        print("-", column)

    print("\nData types:")

    print(df.dtypes)

    print("\nMissing values:")

    print(df.isnull().sum())


# =====================================================
# STATISTICAL SUMMARY
# =====================================================

def statistical_summary(df):

    print("\nSTATISTICAL SUMMARY")

    print("-" * 40)

    print(
        df[
            [
                "fare_amount",
                "distance_km",
                "passenger_count"
            ]
        ].describe()
    )


# =====================================================
# RUN SINGLE VISUALIZATION
# =====================================================

def run_visualization(choice, df):

    name, function = FUNCTIONS[choice]

    print("\nSelected visualization:", name)

    try:

        function(df)

        print("\nVisualization completed successfully!")

    except Exception as error:

        print("\nERROR while generating visualization:")

        print(error)


# =====================================================
# GENERATE ALL VISUALIZATIONS
# =====================================================

def generate_all(df):

    print("\nGenerating all 20 visualizations...")

    successful = 0
    failed = 0

    for number, (name, function) in FUNCTIONS.items():

        print("\n" + "-" * 50)

        print("Generating:", name)

        try:

            function(df)

            successful += 1

        except Exception as error:

            print("Failed:", name)

            print("Reason:", error)

            failed += 1

    print("\n" + "=" * 50)

    print("VISUALIZATION REPORT")

    print("=" * 50)

    print("Successful:", successful)

    print("Failed:", failed)

    print("Output folder:", OUTPUT_DIR)


# =====================================================
# MAIN PROGRAM
# =====================================================

def main():

    print("\nStarting Matplotlib Visualization System...")

    if not os.path.exists(FILE_PATH):

        print("\nERROR: train.csv not found!")

        print("Make sure train.csv is inside C:\\code")

        return

    # Load dataset only once

    df = load_dataset()

    # Clean dataset

    df = clean_dataset(df)

    if df.empty:

        print("\nERROR: No valid records available!")

        return

    print("\nDataset is ready!")

    # Interactive menu loop

    while True:

        show_menu()

        choice = input(
            "\nEnter your choice: "
        ).strip()

        if not choice.isdigit():

            print("\nInvalid input! Enter a number.")

            continue

        choice = int(choice)

        # Exit

        if choice == 0:

            print("\nThank you for using Matplotlib!")

            print("Goodbye!")

            break

        # Generate all visualizations

        elif choice == 21:

            generate_all(df)

        # Dataset information

        elif choice == 22:

            dataset_information(df)

        # Statistical summary

        elif choice == 23:

            statistical_summary(df)

        # Individual visualizations

        elif choice in FUNCTIONS:

            run_visualization(choice, df)

        else:

            print("\nInvalid choice!")

            print("Please select a number from the menu.")


# =====================================================
# PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()
