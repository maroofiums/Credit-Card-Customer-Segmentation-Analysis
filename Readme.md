# Credit Card Customer Segmentation Analysis

## 1. Problem Statement and Overall Objective

**Problem Statement:** The goal of this project is to analyze customer credit card usage data to identify distinct customer segments. Understanding these segments can help a credit card company tailor marketing strategies, optimize product offerings, and manage risk more effectively.

**Overall Objective:** The primary objective is to apply various unsupervised machine learning techniques, specifically Principal Component Analysis (PCA) for dimensionality reduction, and K-Means and DBSCAN for clustering, to group similar customers. Following the clustering, the performance of these algorithms will be evaluated and compared using appropriate metrics, and key insights will be extracted to inform business decisions. The entire process, from data exploration to model evaluation, will be documented to articulate the rationale behind each step and the findings.

## 2. Data Understanding

The dataset `CC GENERAL.csv` contains detailed information about customer credit card usage over a period of time. Each row represents a customer, and the columns describe various attributes related to their credit card behavior.

**Key Features:**

*   `CUST_ID`: Unique identification for every customer.
*   `BALANCE`: Balance amount left in their account to make purchases.
*   `BALANCE_FREQUENCY`: How frequently the balance is updated (0-1, where 1 is frequently updated).
*   `PURCHASES`: Amount of purchases made from the account.
*   `ONEOFF_PURCHASES`: Maximum purchase amount done in one-go.
*   `INSTALLMENTS_PURCHASES`: Amount of installment purchases made.
*   `CASH_ADVANCE`: Cash advanced by the user.
*   `PURCHASES_FREQUENCY`: How frequently purchases are being made (0-1).
*   `ONEOFF_PURCHASES_FREQUENCY`: How frequently one-off purchases are being made (0-1).
*   `PURCHASES_INSTALLMENTS_FREQUENCY`: How frequently installment purchases are being made (0-1).
*   `CASH_ADVANCE_FREQUENCY`: How frequently the cash in advance is being paid.
*   `CASH_ADVANCE_TRX`: Number of transactions made with Cash Advance.
*   `PURCHASES_TRX`: Number of purchase transactions made.
*   `CREDIT_LIMIT`: Credit limit of the customer.
*   `PAYMENTS`: Amount of payment done by the customer.
*   `MINIMUM_PAYMENTS`: Minimum amount of payments made by the customer.
*   `PRC_FULL_PAYMENT`: Percentage of full payment paid by the customer.
*   `TENURE`: Tenure of credit card service for the customer.

## 3. Preprocessing Steps

Data preprocessing is a crucial step to ensure the quality and suitability of the data for machine learning algorithms. The following steps were performed:

1.  **Handling Missing Values**:
    *   Upon initial inspection using `df.info()` and `df.isnull().sum()`, it was identified that `MINIMUM_PAYMENTS` and `CREDIT_LIMIT` columns had missing values.
    *   For `MINIMUM_PAYMENTS`, there were 313 missing values, and for `CREDIT_LIMIT`, there was 1 missing value.
    *   **Rationale**: Missing values can lead to errors or biased results in clustering algorithms. Imputing with the mean is a common and straightforward strategy for numerical data, assuming the missing values are Missing Completely At Random (MCAR) or Missing At Random (MAR). It preserves the overall mean of the column and avoids discarding potentially valuable rows.
    *   **Action**: Missing values in both `MINIMUM_PAYMENTS` and `CREDIT_LIMIT` were imputed with their respective column means.

2.  **Dropping Irrelevant Features**:
    *   The `CUST_ID` column was dropped from the dataset.
    *   **Rationale**: `CUST_ID` is a unique identifier for each customer and does not contain any predictive or behavioral information relevant for clustering. Including it would only add noise and dimensionality without contributing to the identification of customer segments.

3.  **Feature Scaling**:
    *   The numerical features in the DataFrame were scaled using `StandardScaler`.
    *   **Rationale**: Clustering algorithms like K-Means and DBSCAN are distance-based. Features with larger scales can disproportionately influence the distance calculations, leading to biased clustering results. `StandardScaler` transforms the data to have a mean of 0 and a standard deviation of 1, ensuring that all features contribute equally to the distance metrics and preventing features with larger ranges from dominating the clustering process.

## 4. Application and Rationale for PCA (Principal Component Analysis)

Principal Component Analysis (PCA) was applied to reduce the dimensionality of the scaled data while retaining most of its variance. This step is crucial for several reasons:

*   **Simplification**: High-dimensional data can make clustering algorithms computationally expensive and less effective. PCA transforms the data into a lower-dimensional space, simplifying subsequent analyses.
*   **Noise Reduction**: By focusing on the principal components that capture the most variance, PCA can effectively reduce noise in the data.
*   **Improved Visualization**: Reducing the data to a few principal components (e.g., two or three) makes it possible to visualize clusters more clearly.

**Determining the Optimal Number of Components:**

1.  **Initial PCA**: An initial PCA was performed without specifying the number of components to calculate the explained variance ratio for all components.
2.  **Cumulative Explained Variance Plot**: The cumulative explained variance was plotted to visualize how much variance each additional principal component accounts for.
    *   **Rationale**: The goal is to find an 'elbow point' in the plot where adding more components provides diminishing returns in terms of explained variance. This point indicates a good balance between dimensionality reduction and information retention.
3.  **Optimal Components**: From the plot, it was observed that **10 principal components explained approximately 90% of the total variance** in the dataset. While 12 components explained 95% of the variance, 10 components were chosen as a reasonable trade-off to significantly reduce dimensionality (from 17 to 10) while retaining a substantial amount of information.

**Action**: The data was transformed using PCA with 10 components, resulting in a new DataFrame `df_pca`.

## 5. K-Means Clustering

K-Means clustering was applied to the PCA-transformed data (`df_pca`) to identify distinct customer segments. K-Means is a centroid-based clustering algorithm that aims to partition *n* observations into *k* clusters in which each observation belongs to the cluster with the nearest mean (centroid), serving as a prototype of the cluster.

**Determining the Optimal Number of Clusters (k):**

1.  **Elbow Method**: The elbow method was employed to find an appropriate number of clusters. This method involves computing the Within-Cluster Sum of Square (WCSS), also known as inertia, for different values of *k* (number of clusters).
2.  **Plotting Inertia**: The inertia values were plotted against the number of clusters (ranging from 1 to 10).
    *   **Rationale**: The 'elbow' point in the plot indicates a value of *k* where the rate of decrease in WCSS significantly slows down. This point is often considered a good balance between minimizing distortion and avoiding overfitting with too many clusters.
3.  **Optimal K**: Based on the elbow curve, `k=3` was chosen as the optimal number of clusters. Beyond this point, the reduction in inertia becomes less significant.

**Action**: A K-Means model was initialized with `n_clusters=3` and fitted to the `df_pca` data. The resulting cluster labels were added as a new column, 'KMeans_Cluster', to `df_pca`. The clusters were then visualized using the first two principal components to observe their separation.

## 6. DBSCAN Clustering

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) was applied to the PCA-transformed data (`df_pca`). DBSCAN is a density-based non-parametric clustering algorithm that groups together points that are closely packed together (points with many nearby neighbors), marking as outliers points that lie alone in low-density regions.

**Parameters Used and Challenges:**

1.  **Parameter Selection**: The DBSCAN model was initialized with `eps=0.5` and `min_samples=5`.
    *   `eps` (epsilon): The maximum distance between two samples for one to be considered as in the neighborhood of the other. An `eps` of 0.5 means that two points are considered neighbors if their distance is less than or equal to 0.5 in the PCA-transformed space.
    *   `min_samples`: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point. A `min_samples` of 5 means that a point must have at least 5 neighbors (including itself) within the `eps` radius to be considered a core point.
    *   **Rationale**: These parameters were chosen as initial values, often requiring iterative tuning for optimal results. `eps` heavily influences the density definition, while `min_samples` controls the robustness against noise. Choosing appropriate values is critical for DBSCAN's performance and can be challenging without prior domain knowledge or advanced parameter tuning techniques.

2.  **Noise Points**: A significant characteristic of DBSCAN is its ability to identify noise points, which are labeled as -1.
    *   **Observation**: Upon applying DBSCAN, many data points were identified as noise (cluster label -1), indicating that they do not belong to any dense region identified by the algorithm with the chosen parameters.

**Action**: The DBSCAN model was fitted to the `df_pca` data (excluding the K-Means cluster column), and the resulting cluster labels were added as 'DBSCAN_Cluster' to `df_pca`. The clusters were then visualized using the first two principal components, showing the identified clusters and noise points.

## 7. Comparison of K-Means and DBSCAN Clustering Results

To evaluate the performance of both K-Means and DBSCAN, the Silhouette Score was calculated. The Silhouette Score measures how similar an object is to its own cluster (cohesion) compared to other clusters (separation). A higher Silhouette Score indicates better-defined clusters.

*   **K-Means Silhouette Score**: `0.20186`
*   **DBSCAN Silhouette Score**: `-0.38844`

**Interpretation of Silhouette Scores:**

*   **K-Means (Score: 0.20186)**: A silhouette score of approximately 0.2 suggests that the clusters are distinguishable, but there is some overlap or the clusters are not very dense and well-separated. While not a strong score, it indicates that K-Means found a reasonable partition of the data where points are, on average, closer to their own cluster's centroid than to other centroids.

*   **DBSCAN (Score: -0.38844)**: A negative silhouette score, especially one as low as -0.38844, indicates that many data points are likely assigned to the wrong cluster. Specifically, points might be closer to a neighboring cluster than to their assigned cluster. This result is largely influenced by the high number of noise points (-1) identified by DBSCAN, and the fact that the score was calculated on a filtered dataset (excluding noise points). Even with filtering, a negative score suggests that the identified clusters are not well-separated or that the chosen parameters (`eps` and `min_samples`) were not optimal for finding meaningful, dense clusters in this dataset.

**Visual Inspection:**

*   **K-Means Visualization**: The scatter plot of K-Means clusters (using PC1 and PC2) shows three distinct, somewhat spherical groups. While there is some intermixing, the general structure of three clusters is visible.

*   **DBSCAN Visualization**: The DBSCAN plot shows several small, dense clusters, along with a large number of noise points spread throughout the PCA space. This confirms the low silhouette score, as many points were not assigned to any meaningful cluster or were considered outliers.

## 8. Justification for Choosing a 'Best' Algorithm

Based on the comparative analysis, particularly the Silhouette Scores and visual inspection, **K-Means appears to be the more suitable clustering algorithm for this dataset with the current parameter settings.**

**Why K-Means is preferred:**

1.  **Higher Silhouette Score**: K-Means achieved a positive Silhouette Score of approximately 0.20, indicating that its clusters are at least somewhat separated and points within clusters are relatively cohesive. While not a very strong score, it is significantly better than DBSCAN's negative score.
2.  **Meaningful Cluster Structure**: Visual inspection of the K-Means clusters on PC1 and PC2 shows three distinct, albeit somewhat overlapping, groups. This aligns with the expectation of segmenting customers into a few broad categories.
3.  **Predictable Behavior**: K-Means is generally more predictable in its cluster formation, assuming spherical clusters of similar density. For customer segmentation, often a fixed number of segments is desired, which K-Means naturally provides.

**Why DBSCAN was less effective (with current parameters):**

1.  **Negative Silhouette Score**: The highly negative Silhouette Score for DBSCAN (after filtering noise points) indicates that many data points were grouped incorrectly or were closer to other clusters than their assigned one. This suggests a poor clustering structure.
2.  **High Number of Noise Points**: DBSCAN identified a large proportion of data points as noise (-1), meaning they did not belong to any dense region. While DBSCAN's ability to identify noise is a strength, such a high number suggests that the chosen `eps` and `min_samples` parameters were either too strict or not well-suited for the inherent density variations in this dataset. It's possible that the data does not have uniformly dense clusters, or that the clusters are not well-separated by density.
3.  **Parameter Sensitivity**: DBSCAN is highly sensitive to its parameters (`eps` and `min_samples`). Finding optimal parameters can be challenging and often requires extensive experimentation or domain knowledge, which was not exhaustively explored in this analysis. Without proper tuning, DBSCAN might fail to identify meaningful clusters or label too many points as noise.

**Conclusion**: While K-Means provided a more interpretable and quantitatively better clustering result in this instance, it's important to note that both algorithms could potentially yield better results with further parameter tuning and exploration, especially for DBSCAN. However, given the initial runs, K-Means provided a more coherent segmentation.

## 9. Key Insights and Business Implications

The analysis aimed to segment credit card customers to enable targeted strategies. Based on the K-Means clustering results, which showed a more coherent structure than DBSCAN with initial parameters, we can infer three main customer segments. To fully understand these segments, further analysis would be required to characterize the mean values of the original features within each cluster.

**Potential Customer Segments (Hypothetical, requiring further feature analysis per cluster):**

1.  **High-Usage/High-Balance Customers**: This segment might represent customers with high credit limits, frequent purchases (both one-off and installment), significant cash advances, and high balances. Business implications could include offering premium services, loyalty programs, or higher credit limit increases, while also monitoring for potential default risk.
2.  **Low-Usage/Low-Balance Customers**: These could be new customers or those who use their credit cards infrequently, with low balances and minimal purchases/cash advances. Strategies might focus on encouraging more active usage through tailored promotions, educational content on credit card benefits, or lower interest rates on purchases.
3.  **Installment-Focused Customers**: This segment might exhibit a higher frequency of installment purchases and lower one-off purchases, with moderate balances. Targeted promotions for installment plans, financing options for larger purchases, or partnerships with retailers offering installment payments could be effective.

**Thought Process and Decisions Summary:**

*   **Problem Framing**: Clearly defined the objective of customer segmentation for business strategy. This guided all subsequent steps.
*   **Data Preparation**: Prioritized data quality by handling missing values through mean imputation. This decision was based on the numerical nature of the data and the relatively small number of missing entries, preserving the dataset's integrity. Dropping `CUST_ID` was essential to avoid noise and focus on behavioral patterns.
*   **Feature Scaling**: Applied `StandardScaler` to ensure fair contribution of all features to distance-based clustering algorithms, preventing features with larger magnitudes from dominating the analysis.
*   **Dimensionality Reduction (PCA)**: Used PCA to simplify the data, reduce noise, and enable visualization. The selection of 10 components (explaining 90% variance) was a pragmatic choice, balancing information retention with dimensionality reduction, identified by the elbow point in the cumulative explained variance plot.
*   **Clustering Algorithm Selection & Tuning**: Explored two distinct clustering algorithms (K-Means and DBSCAN) to assess different segmentation approaches.
    *   For K-Means, the elbow method provided a clear indication for `k=3`, leading to a stable and interpretable cluster structure.
    *   For DBSCAN, initial parameters (`eps=0.5`, `min_samples=5`) were chosen. The resulting high number of noise points and negative silhouette score indicated that these parameters were not well-suited for the dataset's density distribution, highlighting the sensitivity of DBSCAN to parameter tuning.
*   **Evaluation and Comparison**: Utilized the Silhouette Score as a quantitative metric for cluster quality, complemented by visual inspection of clusters on PC1 and PC2. This dual approach allowed for both statistical and intuitive understanding of the clustering performance.
*   **Algorithm Justification**: Based on the evaluation, K-Means was deemed more appropriate for this dataset with the current parameters due to its positive silhouette score and more interpretable cluster structure. This doesn't rule out DBSCAN's potential with extensive parameter tuning, but for practical purposes, K-Means provided a better initial segmentation.
*   **Insights Derivation**: Recognized the need for further, detailed analysis of cluster characteristics (e.g., mean values of original features per cluster) to translate the statistical segments into actionable business insights.

## 10. Summary and Conclusion

### Data Analysis Key Findings

*   **Data Preprocessing:** Missing values in `CREDIT_LIMIT` (1 value) and `MINIMUM_PAYMENTS` (313 values) were imputed using their respective column means. The `CUST_ID` column was removed, and all numerical features were scaled using `StandardScaler`.
*   **Dimensionality Reduction:** Principal Component Analysis (PCA) successfully reduced the dataset's dimensionality from 17 features to 10 principal components, retaining approximately 90% of the total variance. The resulting `df_pca` DataFrame has a shape of (8950, 10).
*   **K-Means Clustering:**
    *   The elbow method suggested an optimal number of 3 clusters for K-Means.
    *   K-Means clustering with k=3 yielded a Silhouette Score of **0.20186**, indicating moderately defined clusters with some overlap.
*   **DBSCAN Clustering:**
    *   DBSCAN was applied with initial parameters `eps=0.5` and `min_samples=5`.
    *   DBSCAN resulted in a Silhouette Score of **-0.38844** (after excluding noise points), which indicates poor cluster definition and potential misassignments, likely due to parameter sensitivity or the dataset's density distribution.
*   **Clustering Comparison:** K-Means significantly outperformed DBSCAN based on the Silhouette Score, with K-Means showing a positive, albeit moderate, score, while DBSCAN displayed a highly negative score, suggesting that the chosen parameters for DBSCAN were not optimal for the dataset.

### Insights or Next Steps

*   K-Means, with its more favorable Silhouette Score and visually interpretable clusters, is the preferred clustering algorithm for this dataset given the current parameter settings.
*   Further analysis is needed to characterize the specific attributes of the 3 K-Means clusters (e.g., by examining the mean values of original features within each cluster) to derive actionable business insights and tailor strategies for different customer segments.

