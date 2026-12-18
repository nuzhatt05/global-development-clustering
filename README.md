# 🌍 Clustering Countries by Global Development

Unsupervised learning project that groups countries into development levels using health, economic, technology and demographic indicators, deployed as a Streamlit app.

![App screenshot](screenshot.png)

## Overview
- **Data:** World development indicators, 2,704 records across 208 countries (13 years each). Source: [add link]
- **Pipeline:** cleaning → per-capita features → log transform → RobustScaler → PCA → KMeans
- **Output:** each country is assigned to one of four groups: Underdeveloped, Developing, High-Income Small States, Developed

## Key Steps
1. Removed columns with 30–93% missing values (Ease of Business, Business Tax Rate, Hours to do Tax, and others) because median-filling them distorted scaling.
2. Converted total GDP, CO2, energy and tourism to per-capita values so large countries don't dominate.
3. Log-transformed skewed features and scaled with RobustScaler.
4. Reduced to [9] principal components (95% variance) with PCA.
5. Chose K=4 from the elbow curve and silhouette scores (K=3: 0.281, K=4: 0.306, K=5: 0.247).

## Results
| Model | Silhouette |
|---|---|
| KMeans (K=4) | 0.306 |
| Agglomerative (K=4) | 0.283 |
| DBSCAN (eps=1.5, 2 clusters) | 0.374 |

KMeans was deployed: it gives four balanced, interpretable groups (459–897 records each) and can predict new data. DBSCAN's higher score comes from finding only 2 clusters, so it is not comparable. A moderate silhouette is expected, because development is a continuum.

Cluster profiles (mean values):
| Group | Life expectancy (F) | Internet usage |
|---|---|---|
| Underdeveloped | 56.6 | 0.03 |
| Developing | 73.4 | 0.13 |
| High-Income Small States (e.g. Qatar, Monaco, Brunei) | 77.4 | 0.36 |
| Developed | 80.9 | 0.52 |

## Run Locally
```bash
git clone https://github.com/[your-username]/global-development-clustering.git
cd global-development-clustering
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit

## Limitations
Clusters describe patterns in the data and are not official classifications. The dataset has no year column, so the app shows each country's most common cluster across its records.
