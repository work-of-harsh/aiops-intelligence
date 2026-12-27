
# AIOps Intelligence - Dataset Schema

## 1. Project Objective

Create a synthetic production incident dataset for training and evaluating machine learning models.

Initial dataset size: 10,000 records.

## 2. Severity Classification

| Label | Meaning |
|---|---|
| P1 | Critical |
| P2 | High |
| P3 | Medium |
| P4 | Low |

Target distribution:

- P1: 5% (500 records)
- P2: 15% (1,500 records)
- P3: 30% (3,000 records)
- P4: 50% (5,000 records)

## 3. Incident Categories

- database
- api
- network
- authentication
- infrastructure

Target category distribution:

- database: 25%
- api: 25%
- infrastructure: 20%
- network: 20%
- authentication: 10%

## 4. Dataset Columns

| Column | Data Type | Description |
|---|---|---|
| incident_id | String | Unique incident identifier |
| cpu_usage | Float | CPU utilization percentage |
| memory_usage | Float | Memory utilization percentage |
| latency_ms | Float | Application latency in milliseconds |
| error_rate | Float | Failed request percentage |
| db_connections | Float | Database connection utilization percentage |
| network_latency_ms | Float | Network latency in milliseconds |
| request_rate | Float | Incoming requests per second |
| severity | String | P1, P2, P3 or P4 |
| category | String | Incident category |

## 5. Machine Learning Targets

### Model 1: Severity Prediction

Input features:
- cpu_usage
- memory_usage
- latency_ms
- error_rate
- db_connections
- network_latency_ms
- request_rate

Target:
- severity

### Model 2: Incident Category Classification

Input features:
- cpu_usage
- memory_usage
- latency_ms
- error_rate
- db_connections
- network_latency_ms
- request_rate

Target:
- category

## 6. Data Quality Requirements

- 10,000 records.
- Unique incident IDs.
- No missing values in the initial dataset.
- Numeric features must contain valid numeric values.
- CPU and memory utilization must be between 0 and 100.
- Error rate must be between 0 and 100.
- Database connection utilization must be between 0 and 100.
- Severity must contain only P1, P2, P3 and P4.
- Category must contain only the five defined categories.
- Random generation must be reproducible using a fixed seed.

## 7. Data Leakage Prevention

Only information available at prediction time can be used as input.

Do not use:
- Incident resolution time.
- Recovery status.
- Post-incident investigation results.
- Remediation actions.

These variables could reveal information that would not be available when making the original prediction.

## 8. Important Limitations

This is a synthetic dataset.

It is intended for learning:
- Data preprocessing.
- Feature engineering.
- Supervised learning.
- Classification.
- Model evaluation.
- ML experimentation.

Synthetic model accuracy must not be presented as real-world production performance.

Later phases will introduce public datasets and more realistic evaluation.
