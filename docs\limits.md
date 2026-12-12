# Known limits

- Exact pairwise distances use O(n^2) time and O(n^2) temporary memory during fitting.
- Numeric features only; missing-value handling and categorical encoding are not automatic.
- Feature scaling can be sensitive to contaminated reference data.
- A threshold learned from one period may not suit a different operating regime.
- Flagged rows need domain review; an anomaly is not automatically fraud or failure.
