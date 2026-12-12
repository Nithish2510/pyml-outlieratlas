# Design notes

OutlierAtlas implements Local Outlier Factor (LOF) for numeric novelty scoring. It learns
feature means and scales, transforms a reference set, finds each point's k-distance
neighborhood, estimates local reachability density, and compares a point's density with
the densities of its neighbors. New rows are scored against the saved reference set.

The training score distribution determines a configurable contamination quantile threshold.
Rows strictly above that threshold are flagged. Ties can result in fewer flagged rows than
the requested fraction. The score is relative to the local reference data, not a probability.
