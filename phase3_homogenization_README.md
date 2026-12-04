# Phase III fatigue crack growth data homogenization

## Data model
One row = one experimental crack-growth measurement. `curve_key` identifies its source-specific experimental curve. Standardized `deltaK_MPa_sqrt_m` and `dadN_m_per_cycle` are in MPa sqrt(m) and m/cycle, respectively. Natural logs `ln_deltaK`, `ln_dadN` are recomputed from those standardized columns. Material family, environment, and growth-stage labels have canonical companion columns; original labels remain intact.

## Outputs
- `phase3_homogenized_all_with_flags.csv.gz`: full traceable archive, including invalid observations.
- `phase3_homogenized_training_candidates.csv.gz`: positive numeric observations excluding explicitly invalid-stage records; **NOT final leakage-safe training data**. Includes near-threshold and stage-III data.
- `phase3_homogenization_curve_audit.csv`: one row per experimental curve, duplicate/overlap review flags.
- `phase3_homogenization_audit.json`: counts, family coverage, overlap flags.
- `phase3_homogenize.py`: reproducible processing script.

## Scientific cautions
- Source units were standardized in the earlier integration stage, not independently reverified here.
- Missing metadata is left missing. No zero-filling, categorical fabrication, or guessed specimen treatment.
- An identical publication DOI across sources is **not proof** of identical experimental curves. A numerical fingerprint match is a review flag, not authorization to discard a curve.
- No unverified overlapping experiments have been removed. Review publication/curve overlap before train/validation splitting.
- `confirmed_paris_stage` identifies only explicitly labeled Paris-region points. Unspecified-stage data are NOT assumed to be Paris regime.
- Keep the existing held-out AM publication groups untouched. New experiments from those publications must be excluded from model fitting to preserve the old holdout.
- `ln_dadN` is the supervised target; do not use it, `dadN_m_per_cycle`, or crack-growth-stage labels derived from the target as model predictors.
- Imputation, encoding, scaling and any feature selection must be fitted using training folds only.
- Curve-level dependence matters: use publication-grouped or at least curve-grouped validation.
- Mechanical descriptors may be missing nonrandomly. Record missingness and compare models with and without sparse features.

## Conservative exact-curve deduplication
`phase3_homogenized_exact_dedup_candidates.csv.gz` excludes entire curves from the HS steel compilation only when their complete sorted numerical point signatures exactly match an S355 air or corrosion curve. The original S355 records are retained. This removes 98 duplicate HS curves (5,856 measurements), leaving 215,178 preliminary training candidates and 908 distinct curves. Rounded numerical signatures are a practical matching rule, not a substitute for publication-level verification. Non-identical curves with shared DOIs still require manual review.
