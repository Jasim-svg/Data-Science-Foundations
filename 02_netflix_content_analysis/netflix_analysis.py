import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "data" / "netflix_titles.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "images"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data(path):
    df = pd.read_csv(path)
    print("Dataset loaded successfully")
    return df


def clean_data(df):
    cleaned = df.copy()
    for col in ["country", "rating", "director", "cast", "date_added", "duration", "listed_in", "description"]:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Unknown")
    cleaned = cleaned.drop_duplicates().copy()
    return cleaned


def plot_distribution(clean_df):
    counts = clean_df["type"].value_counts()
    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar", color=["#4C78A8", "#F58518"])
    plt.title("Distribution of Movies and TV Shows")
    plt.xlabel("Content Type")
    plt.ylabel("Number of Titles")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "content_type_distribution.png", dpi=200)
    plt.close()

    country_counts = clean_df["country"].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    country_counts.plot(kind="barh", color="#5DA5DA")
    plt.title("Top Countries with Most Netflix Content")
    plt.xlabel("Number of Titles")
    plt.ylabel("Country")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_countries.png", dpi=200)
    plt.close()

    genre_counts = clean_df["listed_in"].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    genre_counts.plot(kind="bar", color="#60BD68")
    plt.title("Top Genres on Netflix")
    plt.xlabel("Genre")
    plt.ylabel("Number of Titles")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "top_genres.png", dpi=200)
    plt.close()

    rating_distribution = clean_df["rating"].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    sns.countplot(data=clean_df, x="rating", order=rating_distribution.index, hue="rating", palette="Set2", legend=False)
    plt.title("Distribution of Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Number of Titles")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rating_distribution.png", dpi=200)
    plt.close()

    titles_per_year = clean_df["release_year"].value_counts().sort_index()
    plt.figure(figsize=(10, 6))
    plt.plot(titles_per_year.index, titles_per_year.values, marker="o", color="#F17CB0")
    plt.title("Titles Added by Release Year")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Titles")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "titles_by_year.png", dpi=200)
    plt.close()


def main():
    df = load_data(DATA_PATH)
    print(df.head())
    print("Shape:", df.shape)
    print(df.info())

    cleaned = clean_data(df)
    print("Rows after cleaning:", cleaned.shape[0])
    print(cleaned["type"].value_counts())

    plot_distribution(cleaned)
    print("Charts saved in the images folder.")


if __name__ == "__main__":
    main()
