# Benchmark POI Datasets

This directory contains the preprocessed **train**, **validation**, **test**, and **POI metadata** files for the four real-world POI check-in datasets used in *Rethinking Data Quality Valuation for Next-POI Prediction*:

| Directory | Dataset | Source | Files |
| :--- | :--- | :--- | :--- |
| `tokyo/` | Tokyo | Foursquare | `train.csv`, `val.csv`, `test.csv`, `poi.csv` |
| `nyc/` | New York City | Foursquare | `train.csv`, `val.csv`, `test.csv`, `poi.csv` |
| `moscow/` | Moscow | Massive-STEPS | `train.csv`, `val.csv`, `test.csv`, `poi.csv` |
| `california/` | California | Gowalla | `train.csv`, `val.csv`, `test.csv`, `poi.csv` |

## Preprocessing Protocol

Following GETNext, users and POIs with fewer than 10 check-ins are filtered out. Each user's check-ins are sorted chronologically, segmented into 24-hour trajectories, and split into training, validation, and test sets in an 8:1:1 ratio. Validation/test check-ins involving users or POIs absent from the training set are excluded.

## File Schemas

- **`train.csv` / `val.csv` / `test.csv`**: Check-in records with `user_id`, `POI_id`, `POI_catid`, `POI_catname`, `latitude`, `longitude`, `UTC_time`, and `trajectory_id`.
- **`poi.csv`**: Per-POI static contextual attributes including `poi_id`, `poi_catid`, `latitude`, `longitude`, `hour_vector_24` (24-hour check-in counts from training check-ins), and `hour_vector_4` (4 coarse time-of-day interval counts from training check-ins).
