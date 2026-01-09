import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import numpy as np

# Load dataset
df = pd.read_csv("../data/train.csv")

# Separar target
X = df.drop("SalePrice", axis=1)
y = df["SalePrice"]

# Selecionar apenas colunas numéricas
X = X.select_dtypes(include=["int64", "float64"])

# Imputar valores ausentes (mediana)
imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X)

# Train / Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Modelo
model = LinearRegression()
model.fit(X_train, y_train)

# Predição
pred = model.predict(X_test)

# Avaliação
print("R²:", r2_score(y_test, pred))

rmse = np.sqrt(mean_squared_error(y_test, pred))
print("RMSE:", rmse)

# Exemplo de previsão para um imóvel do conjunto de teste
example = X_test[0].reshape(1, -1)
predicted_price = model.predict(example)

print("Preço previsto:", round(predicted_price[0], 2))
print("Preço real:", round(y_test.iloc[0], 2))



