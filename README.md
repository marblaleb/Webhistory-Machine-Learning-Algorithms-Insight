# WebHistory Insight Engine (WHIE)

Analiza tu historial de navegación web con Machine Learning y visualiza los resultados en un dashboard interactivo.

## Instalación

```bash
pip install -r requirements.txt
```

## Uso

```bash
streamlit run app.py
```

Abre `http://localhost:8501` y carga tu historial en formato CSV.

## Formato CSV requerido

| Campo | Tipo | Ejemplo |
|---|---|---|
| order | int | 1 |
| id | int | 101 |
| date | string | 5/1/2025 |
| time | string | 09:00:00 |
| title | string | GitHub Homepage |
| url | string | https://github.com |
| visitCount | int | 5 |
| typedCount | int | 2 |
| transition | string | typed |

## Exportar historial desde Chrome

1. Instala la extensión **History Export** (o similar).
2. Exporta como CSV.
3. Carga el archivo en el dashboard.

## Módulos ML

| Módulo | Algoritmo | Propósito |
|---|---|---|
| nlp_engine | TF-IDF + K-Means | Agrupar páginas en temas |
| cluster_engine | DBSCAN + Isolation Forest | Rutinas y anomalías horarias |
| markov_engine | Cadenas de Markov | Predicción del próximo dominio |
| association | FP-Growth | Combos de páginas simultáneas |

## Tests

```bash
pytest tests/ -v
```
