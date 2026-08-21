"""
Análise exploratória de dados (EDA) do dataset de preços de imóveis.

Gera e salva em reports/:
- price_distribution.png : histograma do preço de venda
- correlation_heatmap.png : mapa de calor das correlações entre variáveis numéricas
- top_correlations.png : as variáveis mais correlacionadas com SalePrice
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Preview:")
print(df.head())

print("\nInfo:")
print(df.info())

print("\nValores ausentes (apenas colunas com algum valor faltando):")
missing = df.isna().sum()
print(missing[missing > 0].sort_values(ascending=False))

# ---------------------------------------------------------
# Distribuição do preço de venda
# ---------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.hist(df["SalePrice"], bins=30, color="steelblue", edgecolor="white")
plt.title("Distribuição de Preço de Venda")
plt.xlabel("Preço (US$)")
plt.ylabel("Frequência")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "price_distribution.png", dpi=120)
plt.close()

# ---------------------------------------------------------
# Correlação entre variáveis numéricas
# ---------------------------------------------------------
numeric_df = df.select_dtypes(include=["int64", "float64"])
corr = numeric_df.corr()

plt.figure(figsize=(14, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, square=True, linewidths=0.3)
plt.title("Mapa de correlação entre variáveis numéricas")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "correlation_heatmap.png", dpi=120)
plt.close()

# Top 10 variáveis mais correlacionadas com o preço (positivas ou negativas)
top_corr = corr["SalePrice"].drop("SalePrice").abs().sort_values(ascending=False).head(10)
print("\nTop 10 variáveis mais correlacionadas com SalePrice:")
print(corr["SalePrice"].loc[top_corr.index])

plt.figure(figsize=(8, 6))
corr["SalePrice"].loc[top_corr.index].sort_values().plot(kind="barh", color="darkorange")
plt.title("Top 10 correlações com SalePrice")
plt.xlabel("Coeficiente de correlação (Pearson)")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "top_correlations.png", dpi=120)
plt.close()

print(f"\nGráficos salvos em: {REPORTS_DIR}")
