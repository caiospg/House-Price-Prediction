# 🏠 House Price Prediction

Modelo de regressão para estimar o preço de venda de imóveis residenciais a partir de suas características estruturais, usando o dataset **Ames Housing** (De Cock, 2011), popularizado pela competição do Kaggle [*House Prices - Advanced Regression Techniques*](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

O foco do projeto é um baseline interpretável (Regressão Linear) com ênfase em **análise exploratória e tratamento de dados correto**, não em otimização extrema do modelo.

## Resultados

| Métrica | Valor |
|---|---|
| R² (split de teste) | 0.855 |
| RMSE (split de teste) | ≈ US$ 28.275 |
| R² (validação cruzada, 5-fold) | 0.849 ± 0.025 |

O modelo explica cerca de 85% da variabilidade dos preços, com erro médio de aproximadamente US$ 28 mil — resultado consistente entre um único split e validação cruzada, o que dá mais confiança de que não é um número obtido por sorte de divisão dos dados.

## Pipeline

1. **`src/eda.py`** — análise exploratória: estatísticas descritivas, valores ausentes, distribuição do preço e **mapa de correlação entre as variáveis numéricas** (salvo em `reports/`).
2. **`src/model.py`** — pré-processamento com imputação orientada ao significado de cada valor ausente (veja abaixo), remoção de outliers documentados, treino de Regressão Linear, avaliação (split + validação cruzada) e persistência do modelo.
3. **`src/predict.py`** — carrega o modelo salvo e prevê o preço de um imóvel a partir de um dicionário de características.

## Decisões de pré-processamento (e por quê)

Ao contrário de aplicar imputação por mediana em todas as colunas numéricas de forma cega, cada valor ausente foi tratado de acordo com o que ele *significa* no dataset:

- **`GarageYrBlt` ausente** → a casa não tem garagem (confirmado: nessas linhas, `GarageType` também é nulo). `GarageCars` e `GarageArea` já valem 0 nesses casos, então já sinalizam "sem garagem" — preencher `GarageYrBlt` com o ano de construção da própria casa evita um valor extremo artificial (ex: ano 0) sem duplicar informação já presente em outras colunas.
- **`MasVnrArea` ausente** → a casa não tem revestimento de alvenaria (confirmado: corresponde às linhas onde `MasVnrType` também é nulo). Preenchido com 0, o valor correto — não com a mediana, que inventaria uma área de revestimento inexistente.
- **`LotFrontage` ausente** → aqui sim é um valor genuinamente desconhecido, sem relação com outra coluna. Mediana é a escolha correta.
- **2 outliers removidos**: casas com `GrLivArea` > 4.000 pés² vendidas por menos de US$ 300 mil — área de construção muito acima do normal para o preço, um padrão de venda atípico documentado na literatura sobre esse dataset (não representam o comportamento normal do mercado e distorcem o ajuste de uma regressão linear).

## Gráficos gerados (`reports/`)

- `price_distribution.png` — histograma do preço de venda
- `correlation_heatmap.png` — mapa de calor de todas as correlações numéricas
- `top_correlations.png` — as 10 variáveis mais correlacionadas com o preço (destaque para `OverallQual` e `GrLivArea`)

## Tecnologias

Python · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn · Joblib

## Como rodar

```bash
git clone https://github.com/caiospg/House-Price-Prediction.git
cd House-Price-Prediction

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/eda.py        # gera os gráficos em reports/
python src/model.py      # treina, avalia e salva o modelo
python src/predict.py    # exemplo de previsão com o modelo salvo
```

## Estrutura do projeto

```
House-Price-Prediction/
├── src/
│   ├── eda.py          # Análise exploratória
│   ├── model.py         # Treino e avaliação
│   └── predict.py       # Inferência com o modelo salvo
├── data/
│   └── train.csv        # Dataset Ames Housing
├── reports/              # Gráficos gerados por eda.py
├── requirements.txt
└── README.md
```

## Fonte dos dados

De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*. Journal of Statistics Education, 19(3). Disponibilizado publicamente via [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

## Limitações e próximos passos

- Usa apenas variáveis numéricas — colunas categóricas relevantes (ex: `Neighborhood`, `KitchenQual`) não entram no modelo atual e provavelmente melhorariam a previsão.
- Regressão Linear é um baseline interpretável; modelos como Ridge, Lasso ou Gradient Boosting tendem a performar melhor neste dataset, ao custo de menor interpretabilidade.
