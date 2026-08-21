"""
Carrega o modelo treinado (model.joblib) e prevê o preço de um imóvel a
partir de um dicionário de características.

Uso:
    python predict.py
"""
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model.joblib"
FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.joblib"
FEATURE_MEDIANS_PATH = BASE_DIR / "feature_medians.joblib"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modelo não encontrado. Rode 'python model.py' primeiro para treinar e salvar o modelo."
        )
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    feature_medians = joblib.load(FEATURE_MEDIANS_PATH)
    return model, feature_columns, feature_medians


def predict_price(features: dict, model=None, feature_columns=None, feature_medians=None) -> float:
    """
    features: dicionário com os valores das colunas numéricas usadas no
    treino (veja feature_columns.joblib para a lista exata). Colunas não
    informadas são preenchidas com a MEDIANA daquela coluna no dataset de
    treino (não zero — zero é um valor fora da distribuição real para a
    maioria das colunas e gera previsões irreais).
    """
    if model is None or feature_columns is None or feature_medians is None:
        model, feature_columns, feature_medians = load_model()

    row = {col: features.get(col, feature_medians.get(col, 0)) for col in feature_columns}
    X = pd.DataFrame([row])[feature_columns]
    return float(model.predict(X)[0])


if __name__ == "__main__":
    model, feature_columns, feature_medians = load_model()

    print("=== Previsão de Preço de Imóvel ===")
    print(f"Este modelo usa {len(feature_columns)} características numéricas.")
    print("Exemplo de uso rápido com uma casa fictícia:\n")

    exemplo = {
        "OverallQual": 7,
        "GrLivArea": 1800,
        "GarageCars": 2,
        "GarageArea": 500,
        "TotalBsmtSF": 900,
        "1stFlrSF": 900,
        "FullBath": 2,
        "TotRmsAbvGrd": 7,
        "YearBuilt": 2005,
        "YearRemodAdd": 2005,
        "GarageYrBlt": 2005,
    }

    preco = predict_price(exemplo, model, feature_columns, feature_medians)
    print(f"Características informadas: {exemplo}")
    print(f"\nPreço previsto: US$ {preco:,.2f}")
