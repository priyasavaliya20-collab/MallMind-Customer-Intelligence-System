

# 🛍️ MallMind – Customer Intelligence System 



<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/8c2597da-6f79-48b7-a4bb-5edcbfa2443a" />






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
| 🖼️ `Visulas` | Charts used in this README |
| 📦 `requirements.txt` | Python dependencies |
| 📘 `README.md` | Project documentation |

---

## 🛠 Tools Used



<div>
<img src="https://img.shields.io/badge/Python-6D4BC3?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/Jupyter%20Notebook-9A6B2F?style=for-the-badge&logo=jupyter&logoColor=white"/>
<img src="https://img.shields.io/badge/Pandas-252B50?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/NumPy-3B6FC4?style=for-the-badge&logo=numpy&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-1B7F91?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/SciPy-34488A?style=for-the-badge&logo=scipy&logoColor=white"/>
<img src="https://img.shields.io/badge/Matplotlib-4B3A80?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Seaborn-17566A?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/K--Means-8A5FD6?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/Hierarchical-238E9C?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/DBSCAN-B07D2E?style=for-the-badge&logoColor=white"/>
<img src="https://img.shields.io/badge/PCA-4A74D9?style=for-the-badge&logoColor=white"/>  
</div>

---


## 🎬 Project Demo


<a href="https://drive.google.com/file/d/1OBFsj5vZWe6Vswdbbls0kiipk7JmV345/view?usp=sharing">
  <img src="https://img.shields.io/badge/WATCH%20DEMO-GOOGLE%20DRIVE-8A5FD6?style=for-the-badge&logo=googledrive&logoColor=white&labelColor=252B50"/>
</a>






---

## 🧬 Step 1: Dataset Loading & Exploratory Data Analysis


<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/b33a2194-6d84-48df-93a7-8402ba464037" />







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



> 🎯 **Insight:** `Age` and `Spending_Score` have a negative correlation (**-0.33**), while `Annual_Income` and `Spending_Score` have almost no linear correlation (**0.01**). Their scatter plot still shows clear customer groups.

---

## 🔧 Step 2: Feature Scaling & Feature Selection


<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/217a5836-71da-4157-9be9-b98ded086753" />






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



<img width="1500" height="520" alt="pic " src="https://github.com/user-attachments/assets/432aa48e-1ac1-41db-a12b-ba1e26a2d193" />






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


<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/3ffb7175-e99a-44ee-837f-d4e680df8566" />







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

<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/d2199e2d-b994-4ac3-b616-fc4d3a9e223d" />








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


<img width="1600" height="650" alt="pic " src="https://github.com/user-attachments/assets/b87737ef-623c-43ba-8c8e-6e6f24c3c745" />






| Algorithm | Clusters | Silhouette Score | Noise Points | Needs k in advance |
|---|---|---|---|---|
| 🏆 **K-Means** | 5 | **0.5547** | 0 | Yes |
| Hierarchical | 5 | 0.5538 | 0 | Yes (to cut the tree) |
| DBSCAN | 8 | 0.5197* | 23 | No |

\* DBSCAN score is calculated without noise points, so it covers 177 customers only.

> 🎯 **Insight:** **K-Means** is recommended for deployment. It has the highest silhouette score, assigns every customer and is easy to explain. Hierarchical is very close.

---

## 💡 Step 7: Business Insights & Recommendations


<img width="1600" height="600" alt="pic " src="https://github.com/user-attachments/assets/49c62dae-303b-4f83-b201-441c54e81156" />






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

Thank you for exploring this project! ⭐ **Star the repository** if you found it helpful.

