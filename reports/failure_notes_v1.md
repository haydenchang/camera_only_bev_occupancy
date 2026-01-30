# v1 Failure Notes (from hard-case gallery)

## Failure Mode: Raised curb, crosswalk island, and resurfaced road segments misclassified as free space

### Observed behavior
- The model predicts **free / drivable space** on:
  - Raised curbs
  - Crosswalk islands
  - Road segments repaired with a new layer of cement/asphalt
- These regions appear visually similar to flat road surface in the camera image.
- In BEV predictions, the occupied structure is either missing or fragmented.
- This failure appears repeatedly among the **top-ranked hard cases**.

### Hypothesized root cause (label + geometry interaction)
- Labeling uses LiDAR height thresholding:
  - `occ`: LiDAR points with `z > 0.3 m`
  - `free`: LiDAR points with `z <= 0.3 m`
  - `known_mask = occ OR free`
- For raised curbs / islands / resurfaced road patches:
  - The height difference is **small but abrupt**.
  - LiDAR beams are often:
    - Blocked by curb geometry, or
    - Skim over the top surface without strong returns.
- Resulting label behavior:
  - Little or no `occ` evidence reaches the raised surface.
  - Surrounding ground returns dominate as `free` evidence.
  - The cell is marked as `known_mask = 1` with `occ = 0`.

### What the model learns
- Visually flat regions near the road boundary are consistently labeled as free.
- The model associates curb / island appearance with drivable space.
- This leads to **systematic false negatives** on safety-critical obstacles.

### What this is NOT
- Not a camera–LiDAR projection or calibration error.
- Not random noise or annotation corruption.
- Not primarily a model capacity or architecture limitation.

### Why this matters
- Raised curbs, crosswalk islands, and resurfaced road edges are **physically non-drivable**.
- Misclassifying them as free space is a **planning-critical failure**.
- This issue is **not well reflected in average IoU/F1 metrics** and is primarily exposed via:
  - Hard-case mining
  - Qualitative BEV inspection

### Implications for next stages
- Temporal aggregation may help recover missed obstacle evidence across frames.
- Closed-loop mining is necessary to surface these geometry-driven failures.
- Longer-term fixes may require:
  - Stronger geometric supervision
  - Multi-frame LiDAR aggregation
  - Explicit height-aware or surface-normal cues (out of scope for v1)
