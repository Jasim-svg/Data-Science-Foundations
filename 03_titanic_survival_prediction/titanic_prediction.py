import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"


def load_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    return train_df, test_df


def prepare_data(train_df, test_df):
    feature_columns = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    target_column = "Survived"

    train_df = train_df.copy()
    test_df = test_df.copy()

    for df in [train_df, test_df]:
        df["Sex"] = df["Sex"].astype(str).str.lower().map({"male": 0, "female": 1})
        df["Embarked"] = df["Embarked"].fillna("S").astype(str).str.upper().map({"S": 0, "C": 1, "Q": 2})
        df["Age"] = df["Age"].fillna(df["Age"].median())
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
        df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

    X_train_full = train_df[feature_columns + ["FamilySize", "IsAlone", "FarePerPerson"]]
    y_train_full = train_df[target_column]

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )

    X_test = test_df[feature_columns + ["FamilySize", "IsAlone", "FarePerPerson"]]
    return X_train, y_train, X_val, y_val, X_test


def train_model(X_train, y_train):
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))
    print(classification_report(y_test, predictions))
    return predictions


def main():
    train_df, test_df = load_data(TRAIN_PATH, TEST_PATH)
    X_train, y_train, X_val, y_val, X_test = prepare_data(train_df, test_df)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_val, y_val)

    predictions = model.predict(X_test)
    print("Predictions on test data:", predictions[:10])


if __name__ == "__main__":
    main()
