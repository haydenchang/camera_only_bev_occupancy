# Closed-Loop Learning Report (v1 → v2)

## Setup
- Baseline model: v1 single-frame BEV occupancy
- Data: nuScenes mini_val (40 samples), fixed split
- Hard mining score: loss + 0.2 × entropy (masked cells only)
- v2 training: oversampled top-20% hardest *train* samples, hard_repeat = 2

## Hard-tail comparison (mini_val)

We compare the **top-K hardest validation samples** under v1 vs v2.

| Metric (top-K mean) |    v1 |    v2 | Δ (v2 − v1) |
|---------------------|------:|------:|------------:|
| Masked BCE loss     | 0.652 | 0.558 |           ↓ |
| Entropy             | 0.457 | 0.397 |           ↓ |
| Combined score      | 0.744 | 0.638 |           ↓ |

(↓ indicates improvement)

## Qualitative observations
- The same samples remain hard across v1 and v2 (token overlap in top-K).
- v2 consistently reduces loss and entropy on these cases.
- Dominant failure modes:
  - Raised curbs / crosswalk islands mislabeled as free space.
  - Newly resurfaced road segments with ambiguous height cues.
- These structures remain challenging because LiDAR-derived supervision is inconsistent (ground vs low obstacle ambiguity).

## Key takeaway
Closed-loop hard-case oversampling **reduced the severity of the worst cases** without changing model architecture or labels. Oversampling strength mattered: aggressive oversampling (×4) skewed predictions, while moderate oversampling (×2) provided the best trade-off.

This mirrors real-world data-engine behavior: targeted data emphasis improves long-tail performance, but must be tuned.
