import pandas as pd
import matplotlib.pyplot as plt

# carregar dataset
df = pd.read_csv("../data/train.csv")

print("Preview:")
print(df.head())

print("\nInfo:")
print(df.info())

print("\nMissing values:")
print(df.isna().sum())


plt.figure(figsize=(8,5))
plt.hist(df['SalePrice'], bins=30)
plt.title("Distribuição de Preço de Venda")
plt.xlabel("Preço")
plt.ylabel("Frequência")
plt.show()
