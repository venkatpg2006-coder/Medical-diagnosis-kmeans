import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from kmeans import KMeans


FEATURES = ["glucose", "blood_pressure", "insulin", "bmi", "age", "skin_thickness", "pregnancies", "dpf"]
CLUSTER_NAMES = ["Low Risk", "Medium Risk", "High Risk"]
COLORS = ["#4dffb8", "#f7b731", "#ff4757"]
BG = "#0a0a1a"
CARD = "#0f0f2a"


def compute_purity(true_labels, pred_labels, k):
    label_map = {"Low Risk": 0, "Medium Risk": 1, "High Risk": 2}
    true_numeric = np.array([label_map[l] for l in true_labels])
    total = 0
    for cluster in range(k):
        mask = pred_labels == cluster
        if mask.sum() == 0:
            continue
        counts = np.bincount(true_numeric[mask], minlength=k)
        total += counts.max()
    return total / len(pred_labels)


def elbow_method(X, max_k=8):
    inertias = []
    for k in range(1, max_k + 1):
        m = KMeans(k=k, random_state=42)
        m.fit(X)
        inertias.append(m.inertia)
    return inertias


def main():
    df = pd.read_csv("medical_dataset.csv")
    X = df[FEATURES].values
    true_labels = df["label"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    K = 3
    model = KMeans(k=K, random_state=42)
    model.fit(X_scaled)
    labels = model.labels

    purity = compute_purity(true_labels, labels, K)

    print("=" * 45)
    print("  Medical Diagnosis K-Means Clustering")
    print("=" * 45)
    print(f"  Dataset      : {len(df)} patient records")
    print(f"  Features     : {len(FEATURES)}")
    print(f"  K            : {K}")
    print(f"  WCSS (Inertia): {model.inertia:.2f}")
    print(f"  Purity Score : {purity * 100:.1f}%")
    print(f"  Iterations   : {len(model.inertia_history)}")
    print("-" * 45)
    for i in range(K):
        cnt = (labels == i).sum()
        print(f"  Cluster {i+1}    : {cnt} patients ({cnt/len(df)*100:.0f}%)")
    print("=" * 45)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig = plt.figure(figsize=(22, 16), facecolor=BG)
    fig.suptitle("Medical Diagnosis — K-Means Clustering", fontsize=20,
                 color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(CARD)
    for i in range(K):
        mask = labels == i
        ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=COLORS[i], s=35, alpha=0.75, label=f"Cluster {i+1}", edgecolors="none")
    ax1.set_title("Patient Clusters (PCA)", color="white", fontsize=12)
    ax1.set_xlabel("PCA Component 1", color="white", fontsize=9)
    ax1.set_ylabel("PCA Component 2", color="white", fontsize=9)
    ax1.tick_params(colors="white")
    ax1.legend(facecolor=CARD, labelcolor="white", fontsize=8)
    for sp in ax1.spines.values():
        sp.set_edgecolor("#333366")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(CARD)
    ax2.scatter(df["glucose"], df["bmi"], c=[COLORS[l] for l in labels],
                s=30, alpha=0.7, edgecolors="none")
    ax2.set_xlabel("Glucose (mg/dL)", color="white", fontsize=9)
    ax2.set_ylabel("BMI", color="white", fontsize=9)
    ax2.set_title("Glucose vs BMI", color="white", fontsize=12)
    ax2.tick_params(colors="white")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#333366")

    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(CARD)
    ax3.scatter(df["age"], df["insulin"], c=[COLORS[l] for l in labels],
                s=30, alpha=0.7, edgecolors="none")
    ax3.set_xlabel("Age", color="white", fontsize=9)
    ax3.set_ylabel("Insulin (μU/mL)", color="white", fontsize=9)
    ax3.set_title("Age vs Insulin", color="white", fontsize=12)
    ax3.tick_params(colors="white")
    for sp in ax3.spines.values():
        sp.set_edgecolor("#333366")

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(CARD)
    ax4.plot(range(1, len(model.inertia_history) + 1), model.inertia_history,
             color="#4dffb8", linewidth=2, marker="o", markersize=4)
    ax4.set_xlabel("Iteration", color="white", fontsize=9)
    ax4.set_ylabel("WCSS (Inertia)", color="white", fontsize=9)
    ax4.set_title("Convergence", color="white", fontsize=12)
    ax4.tick_params(colors="white")
    for sp in ax4.spines.values():
        sp.set_edgecolor("#333366")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(CARD)
    inertias = elbow_method(X_scaled)
    ax5.plot(range(1, 9), inertias, color="#c44dff", linewidth=2, marker="o", markersize=5)
    ax5.axvline(x=3, color="#ff4757", linestyle="--", alpha=0.7, label="K=3")
    ax5.set_xlabel("Number of Clusters K", color="white", fontsize=9)
    ax5.set_ylabel("Inertia", color="white", fontsize=9)
    ax5.set_title("Elbow Method", color="white", fontsize=12)
    ax5.tick_params(colors="white")
    ax5.legend(facecolor=CARD, labelcolor="white", fontsize=8)
    for sp in ax5.spines.values():
        sp.set_edgecolor("#333366")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(CARD)
    sizes = [(labels == i).sum() for i in range(K)]
    cluster_labels = [f"Cluster {i+1}\n{sizes[i]} pts" for i in range(K)]
    wedges, texts, autotexts = ax6.pie(
        sizes, labels=cluster_labels, colors=COLORS,
        autopct="%1.0f%%", startangle=90,
        textprops={"color": "white", "fontsize": 9}
    )
    for at in autotexts:
        at.set_color("white")
    ax6.set_title("Cluster Distribution", color="white", fontsize=12)

    plt.savefig("results.png", dpi=150, bbox_inches="tight", facecolor=BG)
    print("\nPlot saved to results.png")

    centroids_original = scaler.inverse_transform(model.centroids)
    centroid_df = pd.DataFrame(centroids_original, columns=FEATURES)
    centroid_df.insert(0, "Cluster", [f"Cluster {i+1}" for i in range(K)])
    centroid_df = centroid_df.round(2)
    print("\nCluster Centroids (original scale):")
    print(centroid_df.to_string(index=False))

    plt.show()


if __name__ == "__main__":
    main()
