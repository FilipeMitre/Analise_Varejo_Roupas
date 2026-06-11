import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor': '#0f0f1a', 'axes.facecolor': '#1a1a2e', 'grid.alpha': 0.2})


# Importação da base de clientes e renomeação das colunas
df = pd.read_csv('Mall_Customers.csv').rename(columns={
    'Age': 'Idade', 'Annual Income (k$)': 'Renda_Anual', 'Spending Score (1-100)': 'Score_Gastos', 'Gender': 'Genero'
})

# Seleção das variáveis e aplicação do escalonamento (StandardScaler)
features = ['Idade', 'Renda_Anual', 'Score_Gastos']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])


# Teste de modelos de 2 a 10 clusters e armazenamento dos resultados para avaliação
k_range = range(2, 11)
models = [KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42).fit(X_scaled) for k in k_range]
inertias = [m.inertia_ for m in models]
scores = [silhouette_score(X_scaled, m.labels_) for m in models]

# Encontrar melhor K
best_k = k_range[np.argmax(scores)]

# Gráficos para validação técnica
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(k_range, inertias, 'o-', color='#e94560')
ax[0].set_title('Método do Cotovelo (Busca pela Inércia)'); ax[0].set_ylabel('Inércia')
ax[1].plot(k_range, scores, 's-', color='#0f3460')
ax[1].set_title('Silhouette Score por K (Busca pelo Maior Valor)'); ax[1].set_ylabel('Score')
for a in ax: 
    a.axvline(x=best_k, color='#f5a623', linestyle='--')
    a.set_xlabel('Número de Clusters (K)')
plt.tight_layout(); plt.savefig('01_determinacao_k.png', dpi=120); plt.show()


# Recuperação do melhor modelo e aplicação dos rótulos (labels) no DataFrame original
kmeans_final = models[np.argmax(scores)]
df['Cluster'] = kmeans_final.labels_

# Dicionário de negócios para renomear os clusters em perfis comerciais reais
nomes_perfil = {0: "Maduros Moderados", 1: "Jovens Moderados", 2: "Poupadores Alta Renda", 
                3: "Premium (Alto Valor)", 4: "Jovens Impulsivos", 5: "Econômicos Baixa Renda"}
df['Perfil'] = df['Cluster'].map(lambda x: nomes_perfil.get(x, f"Cluster {x+1}"))


# Reverção da escala dos centroides para a unidade original (anos, k$ e score de 1-100)
centroids = scaler.inverse_transform(kmeans_final.cluster_centers_)
paleta = sns.color_palette("husl", best_k)

# Plot 2: Painel Duplo Comercial (Renda vs Gastos | Idade vs Gastos)
fig, ax = plt.subplots(1, 2, figsize=(15, 6))

# Scatterplot 1: Renda Anual × Score de Gastos + Centroides (Estrelas Brancas)
sns.scatterplot(data=df, x='Renda_Anual', y='Score_Gastos', hue='Perfil', palette=paleta, ax=ax[0])
ax[0].scatter(centroids[:, 1], centroids[:, 2], c='white', marker='*', s=250, edgecolors='black', zorder=5)
ax[0].set_title('Segmentação: Renda Anual × Score de Gastos')
ax[0].get_legend().remove() 

# Scatterplot 2: Idade × Score de Gastos + Centroides (Estrelas Brancas)
sns.scatterplot(data=df, x='Idade', y='Score_Gastos', hue='Perfil', palette=paleta, ax=ax[1])
ax[1].scatter(centroids[:, 0], centroids[:, 2], c='white', marker='*', s=250, edgecolors='black', zorder=5)
ax[1].set_title('Segmentação: Idade × Score de Gastos')

# Posiciona a legenda compartilhada
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', framealpha=0.3)
plt.tight_layout(); plt.savefig('02_painel_clusters.png', dpi=120); plt.show()

# Plot 3: Heatmap de Médias | Barras de Gênero
fig, ax = plt.subplots(1, 2, figsize=(15, 5))

# Heatmap com a média das variáveis por perfil
sns.heatmap(df.groupby('Perfil')[features].mean(), annot=True, fmt='.1f', cmap='RdYlGn', ax=ax[0])
ax[0].set_title('Heatmap – Características Médias por Perfil')

# Distribuição de Gênero por Perfil
df.groupby(['Perfil', 'Genero']).size().unstack(fill_value=0).plot(
    kind='bar', stacked=False, color=['#e94560', '#0f3460'], ax=ax[1], edgecolor='white', width=0.7
)
ax[1].set_title('Distribuição de Gênero por Perfil')
ax[1].set_xlabel(''); ax[1].legend(title='Gênero')
ax[1].tick_params(axis='x', rotation=25)

plt.tight_layout(); plt.savefig('03_perfil_genero.png', dpi=120); plt.show()


# EXPORTAÇÃO DE RESULTADOS E IMPRESSÃO DO RELATÓRIO

# Resumo das métricas finais alcançadas pelo modelo
print(f"\nPipeline concluído com sucesso! (K={best_k} | Silhouette={silhouette_score(X_scaled, df['Cluster']):.4f})")

# Tabela consolidada com a média descritiva de cada grupo criado
print("\nMédia das variáveis por cluster:\n", df.groupby('Perfil')[features].mean().round(1))

# Nova tabela com os resultados
df.to_csv('resultado_segmentacao.csv', index=False)
print("\nArquivo gerado com sucesso: 'resultado_segmentacao.csv'")