House Price Prediction 
📌 Visão Geral

Este projeto tem como foco o desenvolvimento e a avaliação de um modelo de regressão para estimar preços de imóveis residenciais com base em características estruturais, utilizando Python e bibliotecas de ciência de dados. Demonstrar competências em análise exploratória de dados (EDA) e pré-processamento

🎯 Objetivo do Projeto

Desenvolver e avaliar um modelo de regressão capaz de estimar preços de imóveis residenciais, analisando seu desempenho por meio das métricas R² e RMSE.

🧠 Contexto do Problema

A precificação de imóveis depende de múltiplos fatores, como área construída, número de cômodos, qualidade do imóvel e localização. Modelos de regressão permitem compreender a relação entre essas variáveis e o preço final, além de fornecer estimativas quantitativas. Este projeto utiliza um modelo baseline de Regressão Linear, com foco na interpretação e avaliação do desempenho, e não na otimização extrema do modelo.


🔎 Etapa 1 – Análise Exploratória de Dados (EDA)

Inspeção inicial do dataset
Análise estatística descritiva
Identificação de valores ausentes
Visualização da distribuição do preço dos imóveis
Análise de correlação entre variáveis numéricas
Implementado em: src/eda.py


🔎 Etapa 2 – Pré-processamento dos Dados

Seleção de variáveis numéricas relevantes
Tratamento de valores ausentes (missing values)
Separação entre variáveis explicativas (X) e variável alvo (y)
Divisão dos dados em conjuntos de treino e teste

🔎  Etapa 3 – Modelagem

Treinamento de um modelo de Regressão Linear
Utilização da biblioteca scikit-learn
Ajuste do modelo com dados de treino
Implementado em: src/model.py

🔎 Etapa 4 – Avaliação do Modelo

O desempenho do modelo foi avaliado utilizando as métricas:
R² (Coeficiente de Determinação)
RMSE (Root Mean Squared Error)
Resultados obtidos:
R²: 0.82
RMSE: 36879

Interpretação:
O modelo explica aproximadamente 82% da variabilidade dos preços dos imóveis.
O erro médio de previsão é de cerca de US$ 37 mil, valor esperado para um modelo linear simples.
Os resultados indicam bom desempenho para um modelo baseline.



🛠️ Tecnologias Utilizadas
Python
Pandas
NumPy
Matplotlib / Seaborn
Scikit-learn
PyCharm

