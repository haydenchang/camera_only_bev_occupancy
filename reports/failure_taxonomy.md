# Failure Taxonomy — BEV Occupancy (v1, v2, vT0)

This document summarizes systematic failure modes observed in the camera-only BEV occupancy pipeline, based on qualitative inspection and hard-case mining.

---

## 1. Raised Curbs / Crosswalk Islands

**Description**  
Raised curbs and traffic islands are frequently predicted as free space.

**Why it happens (system-level)**  
- Height thresholding (z > 0.3m) is marginal for curbs.
- Visual appearance resembles road surface.
- Camera lacks reliable depth for shallow height differences.

**Effect of v2 (hard-case oversampling)**  
- Loss/entropy reduced on many such cases.
- Some improvement in confidence, but misclassification persists.

**Effect of temporal averaging (vT0)**  
- Reduces flicker at curb boundaries.
- Does not consistently correct occupancy state.

**Root cause**  
Supervision ambiguity: LiDAR ground vs low obstacle distinction is noisy.

---

## 2. Recently Resurfaced Road Segments

**Description**  
Fresh asphalt/concrete patches predicted as obstacles or free inconsistently.

**Why it happens**  
- Texture and reflectance differ from surrounding road.
- LiDAR returns are sparse or uneven.
- Ground classifier treats some points as elevated.

**Effect of v2**  
- Improved stability on repeated patterns.
- Still appears in hard tail.

**Effect of vT0**  
- Slight reduction in frame-to-frame flipping.

**Root cause**  
Appearance shift without consistent geometric signal.

---

## 3. Thin Vertical Structures (Poles, Signs)

**Description**  
Poles/signposts intermittently missed or fragmented.

**Why it happens**  
- Occupancy grid resolution (0.5m) too coarse.
- LiDAR sparsity + camera projection misalignment.

**Effect of v2**  
- Minimal improvement.

**Effect of vT0**  
- Temporal averaging helps retain detections across frames.

**Root cause**  
Spatial resolution limit + sparse supervision.

---

## 4. Far-Range Sparsity (30–50m)

**Description**  
Predictions are unstable or overly conservative at long range.

**Why it happens**  
- Few LiDAR points supervise these cells.
- Camera pixels cover many meters per cell.

**Effect of v2**  
- Slight IoU improvement, but confidence remains low.

**Effect of vT0**  
- Strong flicker reduction (near-zero flip-rate).

**Root cause**  
Signal sparsity dominates over learning capacity.

---

## 5. Occlusion Boundaries (Vehicle Edges)

**Description**  
Occupancy flips near edges of vehicles or partially occluded regions.

**Why it happens**  
- Small camera viewpoint shifts change visibility.
- Mask intersection shrinks supervision region.

**Effect of v2**  
- Reduced loss on worst cases.
- Still appears in top-K tail.

**Effect of vT0**  
- Significant stability gain.

**Root cause**  
Visibility changes + hard binary thresholding.

---

## 6. Ground-Adjacent Low Obstacles

**Description**  
Low objects (debris, ramps) inconsistently labeled.

**Why it happens**  
- Height threshold near decision boundary.
- Camera cues insufficient for height inference.

**Effect of v2**  
- Slight confidence improvement.

**Effect of vT0**  
- No major accuracy gain.

**Root cause**  
Supervision design, not model capacity.

---

## 7. Label Ambiguity / Supervision Noise

**Description**  
Some failures persist even when prediction visually seems reasonable.

**Why it happens**  
- LiDAR-derived labels collapse 3D ambiguity into 2D BEV.
- Ground vs obstacle labeling inconsistent across scenes.

**Effect of v2**  
- Cannot fully resolve.

**Effect of vT0**  
- Improves temporal consistency, not correctness.

**Root cause**  
Label noise ceiling.

---

## Summary

- Closed-loop training reduced **severity of hard cases** (↓ loss, ↓ entropy).
- Temporal averaging significantly improved **stability**, not accuracy.
- Dominant unresolved failures trace back to **supervision ambiguity**, not architecture.

This indicates future gains would require:
- refined label definitions, or
- multi-height occupancy, or
- explicit ground modeling.
