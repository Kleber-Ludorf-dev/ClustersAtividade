#IMPORTS
import pandas as pd
import numpy as np
import math
import pickle
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer

print("=" * 60)
print("TREINAMENTO DE CLUSTERS - DATASET DE OBESIDADE")
print("=" * 60)

# Configuracoes
ARQUIVO_CSV = "ObesityDataSet_raw_and_data_sinthetic.csv"
SEPARADOR = ","
COLUNA_TARGET = "NObeyesdad"

# Carregar dados
print("\n[1/6] Carregando dados...")
dados = pd.read_csv(ARQUIVO_CSV, sep=SEPARADOR)
print(f"   Dataset: {dados.shape[0]} linhas, {dados.shape[1]} colunas")

# Remove coluna target
if COLUNA_TARGET and COLUNA_TARGET in dados.columns:
    X = dados.drop(columns=[COLUNA_TARGET])
    print(f"   Coluna '{COLUNA_TARGET}' removida")

# Aplica one-hot encoding nas colunas categoricas
cat_cols = X.select_dtypes(include=['object', 'category']).columns
print(f"   Colunas categoricas: {len(cat_cols)}")

if len(cat_cols) > 0:
    print("   Aplicando one-hot encoding...")
    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)

# Trata valores ausentes
imputador = SimpleImputer(strategy='median')
X_imputado = imputador.fit_transform(X)
X = pd.DataFrame(X_imputado, columns=X.columns)

print(f"   Shape final: {X.shape[0]} amostras, {X.shape[1]} features")

# Salva lista de colunas para usar depois
with open("colunas_treino.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)
print("   Lista de colunas salva")

# Normalizacao
print("\n[2/6] Normalizando dados...")
scaler = MinMaxScaler()
normalizador = scaler.fit(X)

with open("normalizador_obesidade.pkl", "wb") as f:
    pickle.dump(normalizador, f)
print("   Normalizador salvo")

X_norm = normalizador.transform(X)

# Determinar numero otimo de clusters
print("\n[3/6] Calculando numero otimo de clusters...")
distortions = []
K_range = range(1, min(15, X_norm.shape[0]))

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(X_norm)
    dist = sum(np.min(cdist(X_norm, kmeans.cluster_centers_, 'euclidean'), axis=1)) / X_norm.shape[0]
    distortions.append(dist)

# Metodo do cotovelo
x0, y0 = K_range[0], distortions[0]
xn, yn = K_range[-1], distortions[-1]
distancias = []

for i in range(len(distortions)):
    x = K_range[i]
    y = distortions[i]
    numerador = abs((yn - y0)*x - (xn - x0)*y + xn*y0 - yn*x0)
    denominador = math.sqrt((yn - y0)**2 + (xn - x0)**2)
    distancias.append(numerador / denominador)

n_clusters_otimo = K_range[np.argmax(distancias)]
print(f"   Numero otimo de clusters: {n_clusters_otimo}")

# Treinar modelo final
print("\n[4/6] Treinando modelo final...")
modelo = KMeans(n_clusters=n_clusters_otimo, random_state=42, n_init='auto')
modelo.fit(X_norm)

with open("cluster_obesidade.pkl", "wb") as f:
    pickle.dump(modelo, f)
print("   Modelo salvo")

# Gerar descricao dos clusters
print("\n[5/6] Gerando descricao dos clusters...")

centroides_norm = modelo.cluster_centers_
centroides_orig = normalizador.inverse_transform(centroides_norm)

df_centroides = pd.DataFrame(centroides_orig, columns=X.columns)
df_centroides['cluster'] = range(len(df_centroides))

with open("centroides_descritivos.pkl", "wb") as f:
    pickle.dump(df_centroides, f)

print("\n" + "=" * 60)
print("PERFIL DOS CLUSTERS")
print("=" * 60)

pd.set_option('display.max_columns', 10)
pd.set_option('display.width', 200)

for i in range(n_clusters_otimo):
    print(f"\n{'='*40}")
    print(f"CLUSTER {i}")
    print(f"{'='*40}")
    
    media_cluster = df_centroides.iloc[i, :-1]
    top_caracteristicas = media_cluster.nlargest(5)
    
    print("\nPrincipais caracteristicas:")
    for feat, valor in top_caracteristicas.items():
        print(f"   {feat}: {valor:.3f}")
    
    print(f"\nTamanho do cluster: {np.sum(modelo.labels_ == i)} amostras")

# Validacao final
print("\n[6/6] Validando qualidade...")

try:
    from sklearn.metrics import silhouette_score
    sil_score = silhouette_score(X_norm, modelo.labels_)
    print(f"   Coeficiente de Silhueta: {sil_score:.4f}")
    if sil_score > 0.5:
        print("   Boa separacao entre clusters")
    elif sil_score > 0.3:
        print("   Separacao razoavel entre clusters")
    else:
        print("   Clusters podem estar sobrepostos")
except:
    print("   Nao foi possivel calcular silhueta")

print("\n" + "=" * 60)
print("TREINAMENTO CONCLUIDO")
print("=" * 60)
print("\nArquivos gerados:")
print("   cluster_obesidade.pkl")
print("   normalizador_obesidade.pkl")
print("   colunas_treino.pkl")
print("   centroides_descritivos.pkl")