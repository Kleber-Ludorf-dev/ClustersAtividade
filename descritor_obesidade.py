import pickle
import pandas as pd
import numpy as np

print("=" * 60)
print("DESCRITOR DE CLUSTERS")
print("=" * 60)

# Carregar modelos
print("\n[1/2] Carregando modelos...")

try:
    with open("cluster_obesidade.pkl", "rb") as f:
        modelo = pickle.load(f)
    print("   Modelo carregado")
    
    with open("normalizador_obesidade.pkl", "rb") as f:
        normalizador = pickle.load(f)
    print("   Normalizador carregado")
    
    with open("centroides_descritivos.pkl", "rb") as f:
        df_centroides = pickle.load(f)
    print("   Centroides carregados")
    
    with open("colunas_treino.pkl", "rb") as f:
        colunas = pickle.load(f)
    print("   Lista de colunas carregada")
    
except FileNotFoundError as e:
    print(f"\nERRO: Arquivo nao encontrado!")
    print(f"Execute primeiro o arquivo 'treino_obesidade.py'")
    exit(1)

n_clusters = len(df_centroides)
print(f"\n   Total de clusters: {n_clusters}")

# Carregar dados originais
print("\n[2/2] Carregando dados originais...")
dados_orig = pd.read_csv("ObesityDataSet_raw_and_data_sinthetic.csv")
print(f"   Dataset: {dados_orig.shape[0]} pacientes")

# Exibir perfil de cada cluster
print("\n" + "=" * 60)
print("PERFIS DOS CLUSTERS")
print("=" * 60)

for cluster_id in range(n_clusters):
    print(f"\n{'='*40}")
    print(f"CLUSTER {cluster_id}")
    print(f"{'='*40}")
    
    tamanho = np.sum(modelo.labels_ == cluster_id)
    percentual = (tamanho / dados_orig.shape[0]) * 100
    print(f"\nTamanho: {tamanho} pacientes ({percentual:.1f}%)")
    
    centroide = df_centroides.iloc[cluster_id, :-1]
    
    # Caracteristicas mais altas
    print(f"\nCaracteristicas mais marcantes:")
    top10 = centroide.nlargest(10)
    for feat, valor in top10.items():
        print(f"   {feat}: {valor:.3f}")
    
    print(f"\nCaracteristicas mais baixas:")
    bottom5 = centroide.nsmallest(5)
    for feat, valor in bottom5.items():
        print(f"   {feat}: {valor:.3f}")
    
    # Identificacao de padroes
    print(f"\nPadroes identificados:")
    
    # Genero
    genero_cols = [c for c in centroide.index if c.startswith('Gender_')]
    if genero_cols:
        genero_dominante = max(genero_cols, key=lambda x: centroide[x])
        genero_nome = genero_dominante.replace('Gender_', '')
        print(f"   Genero predominante: {genero_nome}")
    
    # Transporte
    transporte_cols = [c for c in centroide.index if c.startswith('MTRANS_')]
    if transporte_cols:
        transporte_dominante = max(transporte_cols, key=lambda x: centroide[x])
        transporte_nome = transporte_dominante.replace('MTRANS_', '')
        print(f"   Transporte predominante: {transporte_nome}")
    
    # Historico familiar
    hist_cols = [c for c in centroide.index if c.startswith('family_history_with_overweight_')]
    if hist_cols:
        hist_dominante = max(hist_cols, key=lambda x: centroide[x])
        hist_valor = "Sim" if "yes" in hist_dominante else "Nao"
        print(f"   Historico familiar: {hist_valor}")
    
    # Consumo de agua
    if 'CH2O' in centroide.index:
        agua = centroide['CH2O']
        if agua > 2:
            nivel_agua = "Alto"
        elif agua > 1.5:
            nivel_agua = "Medio"
        else:
            nivel_agua = "Baixo"
        print(f"   Consumo de agua: {nivel_agua} ({agua:.1f} litros/dia)")
    
    # Atividade fisica
    if 'FAF' in centroide.index:
        faf = centroide['FAF']
        if faf > 2:
            nivel_atividade = "Alta"
        elif faf > 1:
            nivel_atividade = "Media"
        else:
            nivel_atividade = "Baixa"
        print(f"   Atividade fisica: {nivel_atividade} ({faf:.1f} dias/semana)")

print("\n" + "=" * 60)
print("DESCRICAO CONCLUIDA")
print("=" * 60)