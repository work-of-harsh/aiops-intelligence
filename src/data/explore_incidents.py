
"""
AIOps Intelligence
Exploratory Data Analysis

Analyzes synthetic production incident data
and generates statistical reports and charts.
"""

from pathlib import Path

import pandas as pd
import matplotlib

# Save plots without opening graphical windows.
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data" / "raw" / "incidents.csv"

OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(str(DATA_FILE))

NUMERIC_FEATURES = [
    "cpu_usage",
    "memory_usage",
    "latency_ms",
    "error_rate",
    "db_connections",
    "network_latency_ms",
    "request_rate"
]

SEVERITY_ORDER = ["P1", "P2", "P3", "P4"]


# --------------------------------------------------
# 2. Basic dataset information
# --------------------------------------------------

print("=" * 55)
print("AIOps Intelligence - Exploratory Data Analysis")
print("=" * 55)

print("\nDataset shape:", df.shape)

print("\nDataset information:")
print(df.info())

print("\nDescriptive statistics:")
print(df[NUMERIC_FEATURES].describe().round(2))

print("\nMissing values:")
print(df.isnull().sum())


# --------------------------------------------------
# 3. Target distribution analysis
# --------------------------------------------------

print("\nSeverity distribution:")
print(df["severity"].value_counts().reindex(SEVERITY_ORDER))

print("\nCategory distribution:")
print(df["category"].value_counts())


# --------------------------------------------------
# 4. Feature averages by severity
# --------------------------------------------------

print("\nAverage metrics by severity:")

severity_means = (
    df.groupby("severity")[NUMERIC_FEATURES]
    .mean()
    .reindex(SEVERITY_ORDER)
)

print(severity_means.round(2))


# --------------------------------------------------
# 5. Feature averages by category
# --------------------------------------------------

print("\nAverage metrics by category:")

category_means = df.groupby("category")[NUMERIC_FEATURES].mean()

print(category_means.round(2))


# --------------------------------------------------
# 6. Correlation analysis
# --------------------------------------------------

correlation = df[NUMERIC_FEATURES].corr()

print("\nFeature correlation matrix:")
print(correlation.round(2))


# --------------------------------------------------
# 7. Outlier analysis using IQR
# --------------------------------------------------

print("\nOutlier counts using IQR:")

for feature in NUMERIC_FEATURES:

    q1 = df[feature].quantile(0.25)
    q3 = df[feature].quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    outlier_count = (
        (df[feature] < lower_limit) |
        (df[feature] > upper_limit)
    ).sum()

    print("{}: {}".format(feature, outlier_count))


# --------------------------------------------------
# 8. Severity distribution chart
# --------------------------------------------------

severity_counts = (
    df["severity"]
    .value_counts()
    .reindex(SEVERITY_ORDER)
)

plt.figure(figsize=(8, 5))

severity_counts.plot(kind="bar")

plt.title("Incident Severity Distribution")
plt.xlabel("Severity")
plt.ylabel("Number of Incidents")
plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(str(OUTPUT_DIR / "severity_distribution.png"))
plt.close()


# --------------------------------------------------
# 9. Category distribution chart
# --------------------------------------------------

plt.figure(figsize=(8, 5))

df["category"].value_counts().plot(kind="bar")

plt.title("Incident Category Distribution")
plt.xlabel("Category")
plt.ylabel("Number of Incidents")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(str(OUTPUT_DIR / "category_distribution.png"))
plt.close()


# --------------------------------------------------
# 10. Numerical feature distributions
# --------------------------------------------------

fig, axes = plt.subplots(2, 4, figsize=(14, 8))

for index, feature in enumerate(NUMERIC_FEATURES):

    row = index // 4
    column = index % 4

    axes[row, column].hist(
        df[feature],
        bins=30
    )

    axes[row, column].set_title(feature)
    axes[row, column].set_ylabel("Frequency")

axes[1, 3].axis("off")

fig.suptitle("Numerical Feature Distributions")

fig.tight_layout()

fig.savefig(str(OUTPUT_DIR / "feature_distributions.png"))
plt.close(fig)


# --------------------------------------------------
# 11. Correlation heatmap
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(correlation.values, vmin=-1, vmax=1)

ax.set_xticks(range(len(NUMERIC_FEATURES)))
ax.set_yticks(range(len(NUMERIC_FEATURES)))

ax.set_xticklabels(NUMERIC_FEATURES, rotation=45, ha="right")
ax.set_yticklabels(NUMERIC_FEATURES)

for i in range(len(NUMERIC_FEATURES)):
    for j in range(len(NUMERIC_FEATURES)):

        ax.text(
            j,
            i,
            "{:.2f}".format(correlation.iloc[i, j]),
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(image, ax=ax, label="Correlation")

ax.set_title("Feature Correlation Matrix")

fig.tight_layout()

fig.savefig(str(OUTPUT_DIR / "correlation_matrix.png"))
plt.close(fig)


# --------------------------------------------------
# 12. Metric comparison by severity
# --------------------------------------------------

fig, axes = plt.subplots(2, 4, figsize=(14, 8))

for index, feature in enumerate(NUMERIC_FEATURES):

    row = index // 4
    column = index % 4

    grouped_data = [
        df.loc[df["severity"] == severity, feature].values
        for severity in SEVERITY_ORDER
    ]

    axes[row, column].boxplot(grouped_data)

    axes[row, column].set_title(feature)
    axes[row, column].set_xticks([1, 2, 3, 4])
    axes[row, column].set_xticklabels(SEVERITY_ORDER)

axes[1, 3].axis("off")

fig.suptitle("Feature Comparison Across Severity Levels")

fig.tight_layout()

fig.savefig(str(OUTPUT_DIR / "severity_boxplots.png"))
plt.close(fig)


# --------------------------------------------------
# 13. Export statistical reports
# --------------------------------------------------

with open(str(OUTPUT_DIR / "eda_summary.txt"), "w") as report:

    report.write("AIOps Intelligence - EDA Summary\n")

    report.write("\nDataset shape:\n")
    report.write(str(df.shape))

    report.write("\n\nDescriptive statistics:\n")
    report.write(df[NUMERIC_FEATURES].describe().to_string())

    report.write("\n\nSeverity distribution:\n")
    report.write(severity_counts.to_string())

    report.write("\n\nCategory distribution:\n")
    report.write(df["category"].value_counts().to_string())

    report.write("\n\nCorrelation matrix:\n")
    report.write(correlation.to_string())

    report.write("\n\nAverage metrics by severity:\n")
    report.write(severity_means.to_string())


print("\nEDA completed successfully!")

print("\nReports saved to:")
print(OUTPUT_DIR)
