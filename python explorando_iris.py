import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 2️⃣ Carregar o dataset iris
iris = sns.load_dataset('iris')

# Exibir as primeiras linhas
print("=== Primeiras linhas do dataset ===")
print(iris.head(), "\n")

# 3️⃣ Análise Exploratória
print("=== Informações gerais ===")
print(iris.info(), "\n")

print("=== Estatísticas descritivas ===")
print(iris.describe(), "\n")

print("=== Contagem de classes ===")
print(iris['species'].value_counts(), "\n")

plt.figure(figsize=(8,5))
sns.histplot(data=iris, x='sepal_length', kde=True)
plt.title('Distribuição do Comprimento da Sépala')
plt.xlabel('Comprimento da Sépala (cm)')
plt.ylabel('Frequência')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(data=iris, x='sepal_length', y='petal_length', hue='species')
plt.title('Relação entre Sépala e Pétala por Espécie')
plt.xlabel('Comprimento da Sépala (cm)')
plt.ylabel('Comprimento da Pétala (cm)')
plt.show()

media_petal_length = iris.groupby('species')['petal_length'].mean()
print("=== Comprimento médio da pétala por espécie ===")
print(media_petal_length, "\n")
maior = media_petal_length.idxmax()
print(f"Espécie com maior comprimento médio de pétala: {maior}\n")

correlacao = iris[['petal_length', 'petal_width']].corr()
print("=== Correlação entre comprimento e largura das pétalas ===")
print(correlacao, "\n")

plt.figure(figsize=(8,5))
sns.barplot(data=iris, x='species', y='sepal_length')
plt.title('Média do Comprimento da Sépala por Espécie')
plt.xlabel('Espécie')
plt.ylabel('Comprimento médio da Sépala (cm)')
plt.show()