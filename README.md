<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1F3A,100:0F766E&height=220&section=header&text=MallMind&fontSize=60&fontColor=ffffff&fontAlignY=36&desc=Customer%20Intelligence%20System&descSize=20&descAlignY=58" width="100%" alt="MallMind banner"/>

# 🛍️ MallMind – Customer Intelligence System — Unsupervised Learning

<img src="images/algorithm_comparison.png" width="100%" alt="K-Means, Hierarchical and DBSCAN comparison"/>

</div>

---

## 📄 Problem Statement

A shopping mall wants to understand its customers and plan targeted marketing instead of sending the same offer to everyone. Using the **Mall Customers dataset (200 customers, 5 columns)**, this project builds clustering models that group customers by **Annual Income** and **Spending Score**.

The work covers EDA, preprocessing, feature scaling and selection, **K-Means** (Elbow and Silhouette), **Agglomerative Hierarchical Clustering** (dendrogram), **DBSCAN** (k-distance plot and grid search), algorithm comparison and business recommendations.

---

## 📂 Project Files

| 📄 File | 📌 Description |
|---|---|
| 📓 `MallMind – Customer Intelligence System.ipynb` | Main notebook — EDA, preprocessing, clustering, comparison, insights |
| 🌐 `MallMind – Customer Intelligence System.html` | HTML export of the notebook with all outputs |
| 📊 `Mall_Customers.csv` | Mall Customers dataset (200 rows × 5 columns) |
| 🖼️ `images/` | Charts used in this README |
| 📦 `requirements.txt` | Python dependencies |
| 📘 `README.md` | Project documentation |

---

## 🛠 Tools Used

![Python](https://img.shields.io/badge/Python-3.13-0B1F3A?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)
![Seaborn](https://img.shields.io/badge/Seaborn-0F766E?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

---

## 🎬 Project Demo

▶️ _Demo video link will be added here._

---

## 🧬 Step 1: Dataset Loading & Exploratory Data Analysis

<div align="center">
<img src="images/age_distribution.png" width="32%" alt="Age distribution"/>
<img src="images/income_distribution.png" width="32%" alt="Annual income distribution"/>
<img src="images/spending_distribution.png" width="32%" alt="Spending score distribution"/>
</div>

### 1.1 Load & Understand

```python
df = pd.read_csv('Mall_Customers.csv')      # (200, 5)
```

> 🎯 **Insight:** 4 numerical columns and 1 categorical column (`Gender`), with **no missing values**. There are 112 female and 88 male customers.

### 1.2 Summary Statistics

| Feature | Mean | Min | Median | Max |
|---|---|---|---|---|
| Age | 38.85 | 18 | 36 | 70 |
| Annual Income (k$) | 60.56 | 15 | 61.5 | 137 |
| Spending Score (1-100) | 50.20 | 1 | 50 | 99 |

### 1.3 Rename, Drop & Encode

```python
df.rename(columns={'Annual Income (k$)': 'Annual_Income',
                   'Spending Score (1-100)': 'Spending_Score'}, inplace=True)
df.drop(columns=['CustomerID'], inplace=True)
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])   # Female = 0, Male = 1
```

> 🎯 **Insight:** `CustomerID` is only an identifier, so it is removed. `Gender` is converted into numbers.

### 1.4 Pairplot & Correlation Heatmap

<div align="center">
<img src="images/pairplot.png" width="49%" alt="Pairplot"/>
<img src="images/correlation_heatmap.png" width="49%" alt="Correlation heatmap"/>
</div>

> 🎯 **Insight:** `Age` and `Spending_Score` have a negative correlation (**-0.33**), while `Annual_Income` and `Spending_Score` have almost no linear correlation (**0.01**). Their scatter plot still shows clear customer groups.

---

## 🔧 Step 2: Feature Scaling & Feature Selection

### 2.1 Scale Features

```python
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[['Age', 'Annual_Income', 'Spending_Score']] = scaler.fit_transform(
    df[['Age', 'Annual_Income', 'Spending_Score']])
```

> 🎯 **Insight:** K-Means and DBSCAN are distance based. Scaling to mean 0 and standard deviation 1 stops one feature from dominating the distance.

### 2.2 Select 2-Feature Subset

```python
df_2f = df_scaled[['Annual_Income', 'Spending_Score']]
```

> 🎯 **Insight:** Income shows earning capacity and spending score shows buying behaviour. Two features also give a clear 2D view without PCA.

---

## 📐 Step 3: K-Means Clustering

<div align="center">
<img src="images/elbow_method.png" width="49%" alt="Elbow method"/>
<img src="images/silhouette_score.png" width="49%" alt="Silhouette score"/>
</div>

### 3.1 Elbow Method

```python
for k in range(1, 11):
    inertia.append(KMeans(n_clusters=k, random_state=42, n_init=10).fit(df_2f).inertia_)
```

> 🎯 **Insight:** Inertia falls from 108.92 at k=4 to 65.57 at k=5, and then decreases slowly. The elbow is at **k = 5**.

### 3.2 Silhouette Score

```python
silhouette_score(df_2f, labels)      # checked for k = 2 to 10
```

> 🎯 **Insight:** The highest score is **0.5547 at k = 5**, so both methods agree.

### 3.3 Final Model

```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['KMeans_Cluster'] = kmeans.fit_predict(df_2f)
```

<div align="center">
<img src="images/kmeans_clusters.png" width="75%" alt="K-Means clusters with centroids"/>
</div>

### 3.4 Cluster Profile

| Cluster | Segment | Customers | Avg Age | Avg Income (k$) | Avg Spending Score |
|---|---|---|---|---|---|
| 0 | ⚖️ Average Customers | 81 | 42.72 | 55.30 | 49.52 |
| 1 | 💎 High Income – High Spending | 39 | 32.69 | 86.54 | 82.13 |
| 2 | 🎉 Low Income – High Spending | 22 | 25.27 | 25.73 | 79.36 |
| 3 | 💼 High Income – Low Spending | 35 | 41.11 | 88.20 | 17.11 |
| 4 | 🪙 Low Income – Low Spending | 23 | 45.22 | 26.30 | 20.91 |

> 🎯 **Insight:** The largest group is Average Customers (81 of 200). The Low Income – High Spending group is the youngest, with an average age of about 25.

---

## 🌳 Step 4: Agglomerative Hierarchical Clustering

<div align="center">
<img src="images/dendrogram.png" width="100%" alt="Dendrogram with Ward linkage"/>
</div>

### 4.1 Dendrogram

```python
Z = linkage(df_2f, method='ward')
dendrogram(Z)
plt.axhline(y=7, color='red', linestyle='--', label='Optimal Cut')
```

> 🎯 **Insight:** The cut line crosses 5 vertical branches, which supports **5 clusters**.

### 4.2 Fit Agglomerative Model

```python
hier_model = AgglomerativeClustering(n_clusters=5, linkage='ward')
df['Hier_Cluster'] = hier_model.fit_predict(df_2f)
```

<div align="center">
<img src="images/kmeans_vs_hierarchical.png" width="100%" alt="K-Means vs Hierarchical"/>
</div>

### 4.3 Cluster Profile

| Cluster | Segment | Customers | Avg Age | Avg Income (k$) | Avg Spending Score |
|---|---|---|---|---|---|
| 0 | 💼 High Income – Low Spending | 32 | 41.00 | 89.41 | 15.59 |
| 1 | 💎 High Income – High Spending | 39 | 32.69 | 86.54 | 82.13 |
| 2 | ⚖️ Average Customers | 85 | 42.48 | 55.81 | 49.13 |
| 3 | 🎉 Low Income – High Spending | 21 | 25.33 | 25.10 | 80.05 |
| 4 | 🪙 Low Income – Low Spending | 23 | 45.22 | 26.30 | 20.91 |

> 🎯 **Insight:** Hierarchical clustering finds the same five segments. **196 of 200 customers** fall in the same segment as K-Means; only 4 border customers differ.

---

## 🔵 Step 5: DBSCAN Clustering

<div align="center">
<img src="images/knn_distance.png" width="49%" alt="4-NN distance plot"/>
<img src="images/dbscan_clusters.png" width="49%" alt="DBSCAN clusters"/>
</div>

### 5.1 Parameter Tuning

```python
eps_values = [0.2, 0.3, 0.4, 0.5, 0.6]
min_samples_values = [3, 4, 5, 6]
```

| eps | min_samples | Clusters | Noise Points | Silhouette (without noise) |
|---|---|---|---|---|
| 0.2 | 4 | 5 | 73 | 0.6173 |
| **0.3** | **4** | **8** | **23** | **0.5197** |
| 0.4 | 4 | 3 | 14 | 0.4576 |
| 0.5 | 4 | 2 | 8 | 0.3876 |

_Selected rows from the 20 combinations tested._

### 5.2 Final Model

```python
dbscan = DBSCAN(eps=0.3, min_samples=4)
df['DBSCAN_Cluster'] = dbscan.fit_predict(df_2f)      # -1 = noise
```

> 🎯 **Insight:** The final model gives **8 clusters and 23 noise points**. `eps=0.2` has a higher score, but it marks 73 of 200 customers as noise.

---

## 📈 Step 6: Algorithm Comparison

<div align="center">
<img src="images/algorithm_comparison.png" width="100%" alt="Three algorithm comparison"/>
</div>

| Algorithm | Clusters | Silhouette Score | Noise Points | Needs k in advance |
|---|---|---|---|---|
| 🏆 **K-Means** | 5 | **0.5547** | 0 | Yes |
| Hierarchical | 5 | 0.5538 | 0 | Yes (to cut the tree) |
| DBSCAN | 8 | 0.5197* | 23 | No |

\* DBSCAN score is calculated without noise points, so it covers 177 customers only.

> 🎯 **Insight:** **K-Means** is recommended for deployment. It has the highest silhouette score, assigns every customer and is easy to explain. Hierarchical is very close.

---

## 💡 Step 7: Business Insights & Recommendations

| Segment | Customers | Recommended Marketing Action |
|---|---|---|
| 💎 High Income – High Spending | 39 | Exclusive memberships, premium rewards and VIP shopping benefits |
| 💼 High Income – Low Spending | 35 | Personalised recommendations and premium product offers |
| 🎉 Low Income – High Spending | 22 | Loyalty points, discounts and budget-friendly promotions |
| 🪙 Low Income – Low Spending | 23 | Seasonal discounts, affordable bundles and special sales |
| ⚖️ Average Customers | 81 | Regular discounts, shopping rewards and festival offers |

> 🎯 **Insight:** Segment-wise campaigns help the mall use its promotion budget better and improve customer engagement.

---

## 📂 Project Workflow

```text
EDA              →  Distributions, pairplot, correlation heatmap
Preprocessing    →  Rename, drop ID, encode Gender
Scaling          →  StandardScaler, 2-feature selection
K-Means          →  Elbow, Silhouette, cluster profiles
Hierarchical     →  Dendrogram (Ward), Agglomerative model
DBSCAN           →  4-NN distance plot, grid search, noise detection
Comparison       →  Clusters, Silhouette Score, noise points
Business         →  Segment-wise marketing actions
```

---

## ⚙️ Installation & Setup

```bash
pip install -r requirements.txt
jupyter notebook "MallMind – Customer Intelligence System.ipynb"
```

📌 Keep `Mall_Customers.csv` in the same folder as the notebook.

---

## ✅ Next Steps

- [ ] Test clustering with all four features (Gender, Age, Annual Income, Spending Score)
- [ ] Add purchase history and visit frequency data
- [ ] Save the scaler and K-Means model with `joblib` to segment new customers
- [ ] Build a dashboard for mall management

---

## 🙏 Thank You

<div align="center">

Thank you for exploring this project! ⭐ **Star the repository** if you found it helpful.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1F3A,100:0F766E&height=110&section=footer" width="100%" alt="footer"/>

</div>
