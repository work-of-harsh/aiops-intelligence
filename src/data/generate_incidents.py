
"""
AIOps Intelligence
Synthetic Production Incident Dataset Generator

Generates 10,000 reproducible synthetic incident records.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_SEED = 42
TOTAL_RECORDS = 10000

SEVERITY_DISTRIBUTION = {
    "P1": 0.05,
    "P2": 0.15,
    "P3": 0.30,
    "P4": 0.50
}

CATEGORY_DISTRIBUTION = {
    "database": 0.25,
    "api": 0.25,
    "infrastructure": 0.20,
    "network": 0.20,
    "authentication": 0.10
}

rng = np.random.RandomState(RANDOM_SEED)


# --------------------------------------------------
# 2. Generate exact label distributions
# --------------------------------------------------

def generate_labels(distribution, total_records):
    labels = []

    for label, proportion in distribution.items():
        count = int(total_records * proportion)
        labels.extend([label] * count)

    labels = np.array(labels)
    rng.shuffle(labels)

    return labels


severity = generate_labels(
    SEVERITY_DISTRIBUTION,
    TOTAL_RECORDS
)

category = generate_labels(
    CATEGORY_DISTRIBUTION,
    TOTAL_RECORDS
)


# --------------------------------------------------
# 3. Generate numerical features
# --------------------------------------------------

def generate_metric(severity_labels, category_labels,
                    severity_means, severity_stds,
                    category_adjustments=None,
                    minimum=0, maximum=None):

    values = np.zeros(TOTAL_RECORDS)

    for level, mean in severity_means.items():

        mask = severity_labels == level

        values[mask] = rng.normal(
            loc=mean,
            scale=severity_stds[level],
            size=np.sum(mask)
        )

    if category_adjustments is not None:

        for incident_type, adjustment in category_adjustments.items():

            mask = category_labels == incident_type
            values[mask] += adjustment

    if maximum is not None:
        values = np.clip(values, minimum, maximum)
    else:
        values = np.maximum(values, minimum)

    return np.round(values, 2)


# CPU utilization (%)
cpu_usage = generate_metric(
    severity,
    category,
    {"P1": 88, "P2": 72, "P3": 50, "P4": 30},
    {"P1": 7, "P2": 10, "P3": 12, "P4": 10},
    {"infrastructure": 7, "api": 3},
    0, 100
)


# Memory utilization (%)
memory_usage = generate_metric(
    severity,
    category,
    {"P1": 90, "P2": 75, "P3": 55, "P4": 35},
    {"P1": 6, "P2": 9, "P3": 12, "P4": 10},
    {"infrastructure": 8, "database": 5},
    0, 100
)


# Application latency (milliseconds)
latency_ms = generate_metric(
    severity,
    category,
    {"P1": 1500, "P2": 850, "P3": 450, "P4": 150},
    {"P1": 250, "P2": 180, "P3": 120, "P4": 50},
    {"database": 250, "network": 200, "api": 150},
    10, 5000
)


# Failed request percentage
error_rate = generate_metric(
    severity,
    category,
    {"P1": 18, "P2": 9, "P3": 4, "P4": 0.5},
    {"P1": 5, "P2": 3, "P3": 2, "P4": 0.3},
    {"api": 2, "authentication": 3},
    0, 100
)


# Database connection utilization (%)
db_connections = generate_metric(
    severity,
    category,
    {"P1": 85, "P2": 70, "P3": 50, "P4": 25},
    {"P1": 8, "P2": 12, "P3": 15, "P4": 10},
    {"database": 15},
    0, 100
)


# Network latency (milliseconds)
network_latency_ms = generate_metric(
    severity,
    category,
    {"P1": 450, "P2": 250, "P3": 120, "P4": 35},
    {"P1": 100, "P2": 70, "P3": 40, "P4": 15},
    {"network": 180},
    1, 2000
)


# Incoming requests per second
request_rate = np.round(
    rng.lognormal(
        mean=5.5,
        sigma=0.7,
        size=TOTAL_RECORDS
    ),
    2
)


# --------------------------------------------------
# 4. Create the Pandas DataFrame
# --------------------------------------------------

incident_ids = [
    "INC-{:05d}".format(i)
    for i in range(1, TOTAL_RECORDS + 1)
]

df = pd.DataFrame({
    "incident_id": incident_ids,
    "cpu_usage": cpu_usage,
    "memory_usage": memory_usage,
    "latency_ms": latency_ms,
    "error_rate": error_rate,
    "db_connections": db_connections,
    "network_latency_ms": network_latency_ms,
    "request_rate": request_rate,
    "severity": severity,
    "category": category
})


# --------------------------------------------------
# 5. Validate dataset
# --------------------------------------------------

assert len(df) == TOTAL_RECORDS
assert df["incident_id"].is_unique
assert not df.isnull().any().any()

assert df["cpu_usage"].between(0, 100).all()
assert df["memory_usage"].between(0, 100).all()
assert df["error_rate"].between(0, 100).all()
assert df["db_connections"].between(0, 100).all()

assert set(df["severity"].unique()) == {
    "P1", "P2", "P3", "P4"
}

assert set(df["category"].unique()) == set(
    CATEGORY_DISTRIBUTION.keys()
)


# --------------------------------------------------
# 6. Export dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "incidents.csv"

df.to_csv(str(OUTPUT_FILE), index=False)


# --------------------------------------------------
# 7. Display summary
# --------------------------------------------------

print("=" * 55)
print("AIOps Intelligence - Dataset Generation Complete")
print("=" * 55)

print("\nDataset shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

print("\nSeverity distribution:")
print(df["severity"].value_counts().sort_index())

print("\nCategory distribution:")
print(df["category"].value_counts().sort_index())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset saved to:")
print(OUTPUT_FILE)

print("\nAll dataset validations passed!")
