# -*- coding: utf-8 -*-
# Inferencia de clusters - classificar novo paciente

import pickle
import numpy as np
import os

# Verificar se arquivos existem
if not os.path.exists("cluster_obesidade.pkl"):
    print("ERRO: Arquivo cluster_obesidade.pkl nao encontrado!")
    print("Execute primeiro: python treino_obesidade.py")
    exit(1)

# Carregar modelos com os nomes CORRETOS
modelo = pickle.load(open("cluster_obesidade.pkl", "rb"))
scaler = pickle.load(open("normalizador_obesidade.pkl", "rb"))
colunas = pickle.load(open("colunas_treino.pkl", "rb"))

print("=== INFERENCIA DE CLUSTER ===\n")
print(f"Informe os valores para {len(colunas)} variaveis:\n")

valores = []
for col in colunas:
    v = float(input(f"{col}: "))
    valores.append(v)

novo = np.array([valores])
novo_norm = scaler.transform(novo)
cluster = modelo.predict(novo_norm)[0]

print(f"\nPaciente pertence ao cluster: {cluster}")