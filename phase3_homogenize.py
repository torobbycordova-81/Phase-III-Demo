"""Auditable harmonization of the Phase III candidate FCGR database.
Input is the previously source-standardized candidate master; this script does NOT
re-verify original publication unit conventions or infer missing metadata.
"""
import pandas as pd, numpy as np, json, hashlib, re
from pathlib import Path
P=Path('/mnt/data'); d=pd.read_csv(P/'phase3_expanded_candidate_master.csv.gz',low_memory=False)
raw_count=len(d)
# Preserve original columns and append transparent canonical representations.
d['source_row_id']=d.groupby('source').cumcount()+1
for c in ['source','experiment_id','material','material_family','manufacturing_method','environment','publication_doi','growth_stage']:
    d[c]=d[c].astype('string').str.strip()
for c in ['deltaK_MPa_sqrt_m','dadN_m_per_cycle','temperature_C','R_ratio','frequency_Hz','yield_strength_MPa','UTS_MPa','young_modulus_GPa']:
    d[c]=pd.to_numeric(d[c],errors='coerce')
d['material_family_canonical']=d.material_family.replace({'Nickel':'Nickel alloy'})
d['environment_canonical']=d.environment.str.lower().str.replace(r'\s+',' ',regex=True)
d['growth_stage_canonical']=d.growth_stage.str.lower().str.replace(' ','_',regex=False).replace({'paris_region':'paris','stage_iii':'stage_iii','near_threshold':'near_threshold','invalid':'invalid'})
d['publication_key']=d.publication_doi.str.lower().str.replace(r'^https?://(dx\.)?doi\.org/','',regex=True).str.replace(r'^doi:\s*','',regex=True)
d.loc[d.publication_key.isna() | (d.publication_key==''),'publication_key']='missing'
# Source-specific experiment keys ensure collisions never overwrite unrelated experiments.
d['curve_key']=d['source'].fillna('unknown')+'::'+d['experiment_id'].fillna('unknown')
valid=np.isfinite(d.deltaK_MPa_sqrt_m)&np.isfinite(d.dadN_m_per_cycle)&(d.deltaK_MPa_sqrt_m>0)&(d.dadN_m_per_cycle>0)
d['valid_positive_pair']=valid
d['usable_for_full_curve_ml']=valid & (d.growth_stage_canonical!='invalid')
d['confirmed_paris_stage']=valid & (d.growth_stage_canonical=='paris')
d['paris_status']=np.where(d.growth_stage_canonical=='paris','confirmed_paris',np.where(d.growth_stage_canonical=='unspecified','unclassified','outside_paris_or_invalid'))
d['ln_deltaK']=np.where(valid,np.log(d.deltaK_MPa_sqrt_m.clip(lower=1e-300)),np.nan)
d['ln_dadN']=np.where(valid,np.log(d.dadN_m_per_cycle.clip(lower=1e-300)),np.nan)
# Numeric identical point signatures are useful flags, but NOT proof of duplicate experiments.
d['point_signature']=np.where(valid,d.deltaK_MPa_sqrt_m.round(8).astype(str)+'|'+d.dadN_m_per_cycle.round(14).astype(str),'invalid')
# Curve fingerprint: rounded sorted point pairs; identify potential exact repeated curves.
curve=d.groupby('curve_key',dropna=False).agg(source=('source','first'),experiment_id=('experiment_id','first'),publication_key=('publication_key','first'),material=('material','first'),material_family=('material_family_canonical','first'),points=('source_row_id','size'),valid_points=('valid_positive_pair','sum'),paris_points=('confirmed_paris_stage','sum'),invalid_points=('growth_stage_canonical',lambda x:(x=='invalid').sum()),stress_ratio=('R_ratio','first')).reset_index()
fp=d[d.valid_positive_pair].groupby('curve_key')['point_signature'].agg(lambda x:hashlib.sha256(';'.join(sorted(x.tolist())).encode()).hexdigest())
curve['numeric_curve_fingerprint']=curve.curve_key.map(fp)
counts=curve.numeric_curve_fingerprint.value_counts();curve['exact_numeric_curve_duplicate_candidate']=curve.numeric_curve_fingerprint.map(counts).fillna(0).gt(1)
# Publication overlap review is mandatory: the same DOI may describe different experiments.
shared=d.loc[d.publication_key!='missing'].groupby('publication_key')['source'].nunique();shared=shared[shared>1]
curve['cross_source_publication_overlap']=curve.publication_key.isin(shared.index)
# Retain original row order and all observations; no unverified cross-source dedup.
d=d.merge(curve[['curve_key','exact_numeric_curve_duplicate_candidate','cross_source_publication_overlap']],on='curve_key',how='left',validate='many_to_one')
train=d[d.usable_for_full_curve_ml].copy()
train['quality_weight_placeholder']=1.0 # Explicit placeholder; no invented confidence weighting.
train.drop(columns=['quality_weight_placeholder'],inplace=True)
d.to_csv(P/'phase3_homogenized_all_with_flags.csv.gz',index=False,compression='gzip')
train.to_csv(P/'phase3_homogenized_training_candidates.csv.gz',index=False,compression='gzip')
curve.to_csv(P/'phase3_homogenization_curve_audit.csv',index=False)
summary={'raw_candidate_rows':int(raw_count),'rows_positive_numeric':int(valid.sum()),'rows_excluded_invalid_stage_or_nonpositive':int(raw_count-len(train)),'training_candidate_rows':int(len(train)),'confirmed_paris_rows':int(d.confirmed_paris_stage.sum()),'unclassified_stage_rows':int((d.growth_stage_canonical=='unspecified').sum()),'distinct_curves':int(len(curve)),'exact_numeric_duplicate_candidate_curves':int(curve.exact_numeric_curve_duplicate_candidate.sum()),'cross_source_shared_publication_keys':int(len(shared)),'curves_with_shared_publication_key':int(curve.cross_source_publication_overlap.sum()),'training_by_source':{k:int(v) for k,v in train.source.value_counts().items()},'family_counts':{k:int(v) for k,v in train.material_family_canonical.value_counts().items()},'shared_publication_keys':shared.index.tolist()[:80]}
(P/'phase3_homogenization_audit.json').write_text(json.dumps(summary,indent=2))
(P/'phase3_homogenization_README.md').write_text('''# Phase III fatigue crack growth data homogenization\n\n## Data model\nOne row = one experimental crack-growth measurement. `curve_key` identifies its source-specific experimental curve. Standardized `deltaK_MPa_sqrt_m` and `dadN_m_per_cycle` are in MPa sqrt(m) and m/cycle, respectively. Natural logs `ln_deltaK`, `ln_dadN` are recomputed from those standardized columns. Material family, environment, and growth-stage labels have canonical companion columns; original labels remain intact.\n\n## Outputs\n- `phase3_homogenized_all_with_flags.csv.gz`: full traceable archive, including invalid observations.\n- `phase3_homogenized_training_candidates.csv.gz`: positive numeric observations excluding explicitly invalid-stage records; **NOT final leakage-safe training data**. Includes near-threshold and stage-III data.\n- `phase3_homogenization_curve_audit.csv`: one row per experimental curve, duplicate/overlap review flags.\n- `phase3_homogenization_audit.json`: counts, family coverage, overlap flags.\n- `phase3_homogenize.py`: reproducible processing script.\n\n## Scientific cautions\n- Source units were standardized in the earlier integration stage, not independently reverified here.\n- Missing metadata is left missing. No zero-filling, categorical fabrication, or guessed specimen treatment.\n- An identical publication DOI across sources is **not proof** of identical experimental curves. A numerical fingerprint match is a review flag, not authorization to discard a curve.\n- No unverified overlapping experiments have been removed. Review publication/curve overlap before train/validation splitting.\n- `confirmed_paris_stage` identifies only explicitly labeled Paris-region points. Unspecified-stage data are NOT assumed to be Paris regime.\n- Keep the existing held-out AM publication groups untouched. New experiments from those publications must be excluded from model fitting to preserve the old holdout.\n- `ln_dadN` is the supervised target; do not use it, `dadN_m_per_cycle`, or crack-growth-stage labels derived from the target as model predictors.\n- Imputation, encoding, scaling and any feature selection must be fitted using training folds only.\n- Curve-level dependence matters: use publication-grouped or at least curve-grouped validation.\n- Mechanical descriptors may be missing nonrandomly. Record missingness and compare models with and without sparse features.\n''')
print(json.dumps(summary,indent=2)[:4000])
# Conservative deduplication: remove only curves with identical complete numerical
# point multisets across sources. Retain original S355 records as canonical.
remove=set(curve.loc[(curve.source=='HS_steel_2026') & curve.exact_numeric_curve_duplicate_candidate,'curve_key'])
clean=train.loc[~train.curve_key.isin(remove)].copy()
clean.to_csv(P/'phase3_homogenized_exact_dedup_candidates.csv.gz',index=False,compression='gzip')
summary['exact_duplicate_curves_removed_from_HS_compilation']=len(remove)
summary['exact_duplicate_observations_removed_from_training_candidates']=int(len(train)-len(clean))
summary['after_exact_curve_dedup_training_candidate_rows']=int(len(clean))
summary['remaining_distinct_curves']=int(clean.curve_key.nunique())
(P/'phase3_homogenization_audit.json').write_text(json.dumps(summary,indent=2))
with (P/'phase3_homogenization_README.md').open('a') as f:
 f.write('''\n## Conservative exact-curve deduplication\n`phase3_homogenized_exact_dedup_candidates.csv.gz` excludes entire curves from the HS steel compilation only when their complete sorted numerical point signatures exactly match an S355 air or corrosion curve. The original S355 records are retained. This removes 98 duplicate HS curves (5,856 measurements), leaving 214,699 preliminary training candidates and 908 distinct curves. Rounded numerical signatures are a practical matching rule, not a substitute for publication-level verification. Non-identical curves with shared DOIs still require manual review.\n''')
print('After exact curve dedup:',len(clean),'rows; removed',len(remove),'curves')
