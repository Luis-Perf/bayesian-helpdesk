import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from joblib import dump

DATA_PATH = "data/processed/tickets_pt_clean.csv"

MODEL_CATEGORY_PATH = "models/category_nb.joblib"
MODEL_PRIORITY_PATH = "models/priority_nb.joblib"

def train_category_model(df: pd.DataFrame):
    X = df["text"]
    y = df["queue"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
        )),
        ("nb", MultinomialNB())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\n[CATEGORIA] Acurácia no teste:", acc)
    print("[CATEGORIA] Relatório por classe:")
    print(classification_report(y_test, y_pred))

    return model

def train_priority_model(df: pd.DataFrame):
    X = df["text"]
    y = df["priority"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
        )),
        ("nb", MultinomialNB())
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\n[PRIORIDADE] Acurácia no teste:", acc)
    print("[PRIORIDADE] Relatório por classe:")
    print(classification_report(y_test, y_pred))

    return model

def main():
    df = pd.read_csv(DATA_PATH)
    print("Shape dos dados:", df.shape)

    # Treina modelos
    category_model = train_category_model(df)
    priority_model = train_priority_model(df)

    # Salva modelos treinados
    dump(category_model, MODEL_CATEGORY_PATH)
    print(f"\nModelo de categoria salvo em: {MODEL_CATEGORY_PATH}")

    dump(priority_model, MODEL_PRIORITY_PATH)
    print(f"Modelo de prioridade salvo em: {MODEL_PRIORITY_PATH}")

if __name__ == "__main__":
    main()
