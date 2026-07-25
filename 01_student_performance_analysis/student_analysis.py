import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "online_retail_sales.csv"


def load_data(path):
    df = pd.read_csv(path)
    print("Dataset loaded successfully")
    return df


def clean_data(df):
    df = df.dropna().copy()
    df = df.drop_duplicates().copy()
    return df


def analyze_region(df, region_name):
    region_df = df[df["Region"].str.lower() == region_name.lower()].copy()
    summary = (
        region_df.groupby("Category", as_index=False)
        .agg(total_quantity=("Quantity", "sum"), total_orders=("OrderID", "count"))
    )
    return region_df, summary


def plot_summary(summary):
    plt.figure(figsize=(8, 4))
    sns.barplot(data=summary, x="Category", y="total_quantity", hue="Category", palette="Set2", legend=False)
    plt.title("Total Quantity by Category")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / "images" / "category_quantity.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.barplot(data=summary, x="Category", y="total_orders", hue="Category", palette="Blues_d", legend=False)
    plt.title("Total Orders by Category")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent / "images" / "category_orders.png", dpi=200)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    print(df.head())
    print("Shape:", df.shape)
    print(df.info())

    clean_df = clean_data(df)
    print("Rows after cleaning:", clean_df.shape[0])

    region_df, summary = analyze_region(clean_df, "Rawalpindi")
    print(region_df.head())
    print(summary)

    plot_summary(summary)
    print("Charts saved in the images folder.")


if __name__ == "__main__":
    main()
