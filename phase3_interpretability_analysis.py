from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
D=Path(__file__).parent
num=['ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa']
cat=['environment_canonical','material_family_canonical','manufacturing_method']
cols=['split_policy','publication_key','ln_dadN']+num+cat
x=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
x=x[x.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy().reset_index(drop=True)
x['frequency_Hz']=np.log1p(x['frequency_Hz'].clip(lower=0))
r=pd.read_csv(D/'phase3_selected_xgb_oof_predictions.csv.gz')
cv=list(GroupKFold(n_splits=5).split(x,groups=x.publication_key))
# Verify exact out-of-fold row alignment, not merely similar row counts
for config in ['baseline','shallower']:
 parts=[]
 for fold,(_,iv) in enumerate(cv,1):
  sub=r[(r.config==config)&(r.fold==fold)]
  assert len(sub)==len(iv)
  assert np.array_equal(sub.publication_key.to_numpy(),x.iloc[iv].publication_key.to_numpy())
  assert np.allclose(sub.y_true.to_numpy(),x.iloc[iv].ln_dadN.to_numpy(),equal_nan=True)
  z=sub.copy();z['ln_deltaK']=x.iloc[iv].ln_deltaK.to_numpy();parts.append(z)
 out=pd.concat(parts,ignore_index=True)
 out['deltaK_bin']=pd.qcut(out.ln_deltaK,5,duplicates='drop')
 group=out.groupby(['material_family','deltaK_bin'],observed=True).agg(observations=('absolute_error','size'),MAE=('absolute_error','mean'),bias_true_minus_pred=('residual','mean'),p90_absolute_error=('absolute_error',lambda s:s.quantile(.9)),publications=('publication_key','nunique')).reset_index()
 group['configuration']=config
 group.to_csv(D/f'phase3_{config}_deltaK_residual_bins.csv',index=False)
 print('Aligned',config,len(out),flush=True)
# Publication-held-out grouped permutation importance. Score is mean per-publication MAE increase.
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='Unknown')),('enc',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
params=dict(n_estimators=240,max_depth=3,learning_rate=.06,min_child_weight=3,reg_lambda=1,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42)
rows=[]
for fold,(it,iv) in enumerate(cv,1):
 a,b=x.iloc[it],x.iloc[iv]
 model=XGBRegressor(**params)
 xa=pre.fit_transform(a[num+cat]);xb=pre.transform(b[num+cat]);model.fit(xa,a.ln_dadN.to_numpy())
 yt=b.ln_dadN.to_numpy();pub=b.publication_key.to_numpy()
 def pubmae(pred):
  return pd.DataFrame({'p':pub,'e':np.abs(yt-pred)}).groupby('p').e.mean().mean()
 base=pubmae(model.predict(xb))
 for col in num+cat:
  # permute within held-out fold; repeated seeds for stability
  for rep in range(3):
   rng=np.random.default_rng(1000+fold*100+rep)
   bb=b[num+cat].copy();bb[col]=rng.permutation(bb[col].to_numpy())
   score=pubmae(model.predict(pre.transform(bb)))
   rows.append({'fold':fold,'feature':col,'repeat':rep,'baseline_publication_MAE':base,'permuted_publication_MAE':score,'increase_MAE':score-base})
 print('importance fold',fold,'done',flush=True)
pd.DataFrame(rows).to_csv(D/'phase3_xgb_grouped_permutation_fold_results.csv',index=False)
s=pd.DataFrame(rows).groupby('feature').agg(mean_MAE_increase=('increase_MAE','mean'),std_MAE_increase=('increase_MAE','std'),min_MAE_increase=('increase_MAE','min'),max_MAE_increase=('increase_MAE','max')).sort_values('mean_MAE_increase',ascending=False)
s.to_csv(D/'phase3_xgb_grouped_permutation_summary.csv')
print(s.to_string())
