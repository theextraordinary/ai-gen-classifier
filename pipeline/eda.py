import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from scipy.stats import ttest_ind

df = pd.read_csv("dataset_features.csv")

os.makedirs("eda2", exist_ok=True)

print(df.info())
print(df.describe())


# ---------------------------------
# Split dataset by label
# ---------------------------------

real = df[df["label"] == 0]
ai = df[df["label"] == 1]


# ---------------------------------
# Class distribution
# ---------------------------------

plt.figure()
sns.countplot(x="label", data=df)
plt.title("Class Distribution")
plt.savefig("eda2/class_distribution.png", dpi=300, bbox_inches="tight")
plt.close()


# =====================================
# 1️⃣ Mean Feature Comparison
# =====================================

mean_real = real.drop("label", axis=1).mean()
mean_ai = ai.drop("label", axis=1).mean()

comparison = pd.DataFrame({
    "Real": mean_real,
    "AI": mean_ai
})

comparison.plot(kind="bar", figsize=(14,6))
plt.title("Mean Feature Comparison")
plt.ylabel("Feature Value")
plt.xticks(rotation=45)
plt.savefig("eda2/mean_feature_comparison.png", dpi=300, bbox_inches="tight")
plt.close()


# =====================================
# 2️⃣ Variance Comparison
# =====================================

var_real = real.drop("label", axis=1).var()
var_ai = ai.drop("label", axis=1).var()

variance = pd.DataFrame({
    "Real": var_real,
    "AI": var_ai
})

variance.plot(kind="bar", figsize=(14,6))
plt.title("Feature Variance Comparison")
plt.xticks(rotation=45)
plt.savefig("eda2/variance_comparison.png", dpi=300, bbox_inches="tight")
plt.close()


# =====================================
# 3️⃣ Overlay Feature Distributions
# =====================================

for col in df.columns[:-1]:

    plt.figure()

    sns.kdeplot(real[col], label="Real", fill=True)
    sns.kdeplot(ai[col], label="AI", fill=True)

    plt.title(f"Distribution Comparison: {col}")
    plt.legend()

    filename = f"eda2/distribution_{col}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


# =====================================
# 4️⃣ Boxplot comparison
# =====================================

for col in df.columns[:-1]:

    plt.figure()

    sns.boxplot(x="label", y=col, data=df)

    plt.title(f"Boxplot Comparison: {col}")

    filename = f"eda2/boxplot_{col}.png"
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


# =====================================
# 5️⃣ Statistical Significance (t-test)
# =====================================

results = []

for col in df.columns[:-1]:

    stat, p = ttest_ind(real[col], ai[col], equal_var=False)

    results.append({
        "feature": col,
        "p_value": p
    })

ttest_df = pd.DataFrame(results)
ttest_df = ttest_df.sort_values("p_value")

ttest_df.to_csv("eda2/feature_ttest_results.csv", index=False)

print("\nTop discriminative features (lowest p-values):")
print(ttest_df.head(10))