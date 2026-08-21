"""
Treina um modelo baseline de Regressão Linear para prever o preço de venda
de imóveis (dataset Ames Housing).

Melhorias em relação à primeira versão:
- Imputação de valores ausentes leva em conta o SIGNIFICADO do dado ausente
  em vez de aplicar mediana cegamente em todas as colunas numéricas:
    - GarageYrBlt ausente = casa não tem garagem (confirmado nos dados: nas
      81 linhas onde falta, GarageType também é NaN). GarageCars e
      GarageArea já são 0 (não NaN) nesses casos, então já sinalizam "sem
      garagem" por conta própria. Preenchemos GarageYrBlt com o YearBuilt
      da própria casa (um valor neutro) em vez da mediana global ou de uma
      flag binária extra — testamos a flag e ela causa multicolinearidade
      forte com GarageCars/GarageArea, produzindo um coeficiente espúrio.
    - MasVnrArea ausente = casa não tem revestimento de alvenaria (confirmado:
      corresponde às linhas onde MasVnrType também é NaN). Preenchido com 0,
      não com a mediana.
    - LotFrontage ausente = valor genuinamente desconhecido (não corresponde
      a nenhuma outra coluna). Mediana é a escolha correta aqui.
- Remove os 2 outliers documentados do dataset Ames Housing (casas com
  GrLivArea > 4000 vendidas por menos de US$ 300.000 — área muito acima do
  normal para o preço, indicando venda atípica, não um padrão de mercado).
- Reporta também a métrica via validação cruzada (5-fold), não só um único
  split treino/teste, para uma estimativa mais robusta do desempenho.
- Salva o modelo treinado em disco (joblib) para reuso em predict.py.
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

FEATURE_COLUMNS_PATH = BASE_DIR / "feature_columns.joblib"


def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)

    # Remove os outliers documentados do dataset (ver docstring do módulo)
    outlier_mask = (df["GrLivArea"] > 4000) & (df["SalePrice"] < 300000)
    n_outliers = outlier_mask.sum()
    if n_outliers:
        print(f"Removendo {n_outliers} outlier(s) conhecido(s) (GrLivArea > 4000 "
              f"com SalePrice < 300000).")
    df = df[~outlier_mask].reset_index(drop=True)

    y = df["SalePrice"]
    X = df.drop(columns=["SalePrice"])
    X = X.select_dtypes(include=["int64", "float64"])

    # --- Imputação com significado ---
    X = X.copy()

    # GarageYrBlt ausente = sem garagem. GarageCars e GarageArea já vêm
    # como 0 (não NaN) nesses casos, então já capturam "sem garagem" -
    # criar uma flag binária adicional aqui gera multicolinearidade forte
    # com essas colunas (testado: produzia coeficiente de -178 mil para
    # "ter garagem", um sinal claramente espúrio). Em vez disso, preenchemos
    # com o ano de construção da própria casa (YearBuilt) como um valor
    # neutro, que não introduz um ano "ano 0" artificial e extremo.
    X["GarageYrBlt"] = X["GarageYrBlt"].fillna(X["YearBuilt"])

    # MasVnrArea ausente = sem revestimento de alvenaria
    X["MasVnrArea"] = X["MasVnrArea"].fillna(0)

    # LotFrontage ausente = valor genuinamente desconhecido -> mediana
    X["LotFrontage"] = X["LotFrontage"].fillna(X["LotFrontage"].median())

    return X, y


def main():
    X, y = load_and_clean_data()
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Medianas de cada coluna (dataset já limpo) -- usadas por predict.py
    # como valor padrão para qualquer característica não informada pelo
    # usuário. Zero seria um valor irreal para a maioria das colunas
    # (ex.: LotArea=0, OverallCond=0) e jogaria a entrada para fora da
    # distribuição que o modelo aprendeu, gerando previsões absurdas.
    feature_medians = X.median().to_dict()

    # --- Avaliação no split de teste ---
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))

    print(f"R² (split de teste): {r2:.4f}")
    print(f"RMSE (split de teste): {rmse:,.2f}")

    # --- Avaliação por validação cruzada (5-fold) ---
    cv_scores = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")
    print(f"\nR² por validação cruzada (5-fold): "
          f"{cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

    # --- Exemplo de previsão ---
    example = X_test.iloc[[0]]
    predicted_price = model.predict(example)[0]
    print(f"\nExemplo -> Preço previsto: {predicted_price:,.2f} | "
          f"Preço real: {y_test.iloc[0]:,.2f}")

    # --- Persistência ---
    joblib.dump(model, MODEL_PATH)
    joblib.dump(feature_columns, FEATURE_COLUMNS_PATH)
    joblib.dump(feature_medians, BASE_DIR / "feature_medians.joblib")
    print(f"\nModelo salvo em: {MODEL_PATH}")


if __name__ == "__main__":
    main()
