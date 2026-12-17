import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

random_state = 42

# Load cleaned data; raw file is never modified.
df = pd.read_csv("data_clean.csv")

target = "environmental_condition"
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if c != "row_id"]

os.makedirs("figs", exist_ok=True)

# ---- 1. Histograms of numeric predictors ----
n = len(numeric_cols)
ncols = 4
nrows = int(np.ceil(n / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4 * nrows))
axes = axes.flat
for i, col in enumerate(numeric_cols):
    axes[i].hist(df[col].dropna(), bins=30, edgecolor="black", alpha=0.7)
    axes[i].set_title(col)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("Count")
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Histograms of numeric predictors", fontsize=14)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
fig.savefig("figs/histograms.png", dpi=100)
plt.close(fig)

# ---- 2. Boxplots of key predictors grouped by target class ----
box_cols = ["air_temperature_c", "relative_humidity_pct", "soil_temperature_c",
            "soil_moisture_pct", "soil_ph", "soil_ec_ds_m"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flat
for i, col in enumerate(box_cols):
    df.boxplot(column=col, by=target, ax=axes[i])
    axes[i].set_title(col)
    axes[i].set_xlabel("")
fig.suptitle("Boxplots of key predictors by environmental_condition", fontsize=14)
fig.tight_layout(rect=[0, 0.03, 1, 0.97])
fig.savefig("figs/boxplots.png", dpi=100)
plt.close(fig)

# ---- 3. Pearson correlation heatmap ----
pearson = df[numeric_cols].corr(method="pearson")
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(pearson, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(numeric_cols)))
ax.set_yticklabels(numeric_cols, fontsize=8)
ax.set_title("Pearson correlation matrix")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("figs/pearson_heatmap.png", dpi=100)
plt.close(fig)

# ---- 4. Spearman correlation heatmap ----
spearman = df[numeric_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(spearman, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=90, fontsize=8)
ax.set_yticks(range(len(numeric_cols)))
ax.set_yticklabels(numeric_cols, fontsize=8)
ax.set_title("Spearman correlation matrix")
fig.colorbar(im, ax=ax)
fig.tight_layout()
fig.savefig("figs/spearman_heatmap.png", dpi=100)
plt.close(fig)

# ---- 5. PCA plot (class separability) ----
X = df[numeric_cols].values
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=random_state)
X_pca = pca.fit_transform(X_scaled)
le = LabelEncoder()
y_enc = le.fit_transform(df[target])
fig, ax = plt.subplots(figsize=(8, 6))
for idx, cls in enumerate(le.classes_):
    mask = y_enc == idx
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=cls, alpha=0.6, s=20)
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
ax.set_title("PCA of numeric predictors colored by environmental_condition")
ax.legend(title="Class", fontsize=8)
fig.tight_layout()
fig.savefig("figs/pca_plot.png", dpi=100)
plt.close(fig)

# ---- 6. VIF per predictor ----
print("VIF per predictor:")
for col in numeric_cols:
    others = [c for c in numeric_cols if c != col]
    lr = LinearRegression().fit(df[others], df[col])
    r2 = lr.score(df[others], df[col])
    vif = 1 / (1 - r2)
    print(f"  {col}: {vif:.2f}")

# ---- 7. Outlier counts per method ----
print("\nOutlier counts per method:")
for col in numeric_cols:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    iqr_cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    z_cnt = int((np.abs((s - s.mean()) / s.std()) > 3).sum())
    print(f"  {col}: IQR={iqr_cnt}, z-score={z_cnt}")

iso = IsolationForest(contamination=0.05, random_state=random_state)
iso_pred = iso.fit_predict(df[numeric_cols])
print(f"  Isolation Forest outliers: {int((iso_pred == -1).sum())}")

lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
lof_pred = lof.fit_predict(df[numeric_cols])
print(f"  LOF outliers: {int((lof_pred == -1).sum())}")

print("\nSaved figures: figs/histograms.png, figs/boxplots.png, "
      "figs/pearson_heatmap.png, figs/spearman_heatmap.png, figs/pca_plot.png")
