# Data Source and Verification

## Source

- **Dataset:** Telco Customer Churn (IBM Sample Data Sets)
- **Primary distribution:** Kaggle — <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
- **Original publisher:** IBM. Upstream IBM page: <https://community.ibm.com/community/user/businessanalytics/blogs/steven-macko/2019/07/11/telco-customer-churn-1113>
- **Reference implementation:** <https://github.com/IBM/telco-customer-churn-on-icp4d>
- **Local file:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Retrieved:** 2026-12-07

## License

There is **no single authoritative license** published with this dataset, so the
position is recorded here rather than asserted:

- The Kaggle dataset page states only *"Data files © Original Authors"* and does
  not attach an open-source license.
- The IBM page linked above does not state a license either.
- IBM's reference repository (`IBM/telco-customer-churn-on-icp4d`) is licensed
  **Apache 2.0**, and that license is commonly cited as covering the sample data
  as distributed by IBM (e.g. Databricks Marketplace attributes the dataset as
  "licensed under Apache 2.0, Copyright IBM").

**Working assumption for this portfolio project:** the data is used for
non-commercial educational purposes under the Apache 2.0 attribution above, with
IBM credited as the source. This assumption is *not* legal advice. The raw file is
therefore **not redistributed**: it is git-ignored, and `README`/setup docs point to
the upstream source instead of hosting a copy. Revisit this note if the project is
ever used commercially.

## Verification (performed 2026-12-07)

Summarized with Python/pandas; the full CSV was never printed.

| Check | Result |
| --- | --- |
| File exists | Yes |
| Size | 977,501 bytes |
| SHA-256 | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |
| UTF-8 decodable | Yes |
| Shape | 7,043 rows × 21 columns |
| Duplicate rows | 0 |
| `customerID` unique | Yes (7,043 distinct) |
| Constant columns | None |
| Git-ignored | Yes — `.gitignore:25 data/raw/*` |

### Columns

`customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`,
`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`,
`OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
`StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`,
`MonthlyCharges`, `TotalCharges`, `Churn`

Column types as read: 3 numeric (`SeniorCitizen`, `tenure` int64;
`MonthlyCharges` float64), 18 string. `TotalCharges` is read as string — see below.

### Target: `Churn`

| Label | Count | Share |
| --- | --- | --- |
| No | 5,174 | 73.46% |
| Yes | 1,869 | 26.54% |

Exactly two labels, no missing or unexpected values. Class imbalance is moderate
(minority ≈ 26.5%), which motivates using precision/recall and PR-AUC rather than
accuracy alone in later phases.

### Missingness and integrity

- No `NaN` values in any column.
- **11 blank strings in `TotalCharges`** (rows 488, 753, 936, 1082, 1340, …).
  These parse as non-numeric and are the only integrity defect found. They are
  consistent with customers whose `tenure` is 0, i.e. not yet billed.
- No duplicate rows, no duplicate IDs, no constant columns.

These blanks are **deliberately left untouched** here; cleaning and type fixing is
T2.1 (`src/data.py`). Recording them now ensures the issue is handled explicitly
rather than silently coerced to `NaN` during modeling.

## Notes

- The raw file is treated as immutable. No cell was edited during verification.
- `data/raw/` is git-ignored, so the dataset is reproducible only by downloading
  from the source above; the SHA-256 above can be used to confirm a fresh copy.
