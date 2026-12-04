from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
D=Path(__file__).parent
num=['ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa']
cat=['environment_canonical','material_family_canonical','manufacturing_method']
cols=['split_policy','publication_key','ln_dadN']+num+cat
df=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
df=df[df.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy()
df['frequency_Hz']=np.log1p(df['frequency_Hz'])
all_predictions=[];fold_metrics=[]
for fold,(itr,iva) in enumerate(GroupKFold(n_splits=5).split(df,groups=df.publication_key),1):
 a,b=df.iloc[itr],df.iloc[iva]
 for variant,excluded in [('full',[]),('reduced',['young_modulus_GPa','yield_strength_MPa','UTS_MPa'])]:
  ns=[c for c in num if c not in excluded]
  pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),ns),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='Unknown')),('enc',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
  xa=pre.fit_transform(a[ns+cat]);xb=pre.transform(b[ns+cat])
  m=XGBRegressor(n_estimators=240,max_depth=3,learning_rate=.06,min_child_weight=3,reg_lambda=1,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42)
  m.fit(xa,a.ln_dadN.to_numpy());p=m.predict(xb);y=b.ln_dadN.to_numpy()
  all_predictions.append(pd.DataFrame({'row_id':b.index.to_numpy(),'fold':fold,'publication_key':b.publication_key.to_numpy(),'material_family':b.material_family_canonical.fillna('Unknown').to_numpy(),'variant':variant,'y_true':y,'y_pred':p,'absolute_error':np.abs(y-p)}))
  fold_metrics.append({'fold':fold,'variant':variant,'R2':r2_score(y,p),'MAE':np.abs(y-p).mean()})
 print('completed fold',fold,flush=True)
preds=pd.concat(all_predictions,ignore_index=True)
preds.to_csv(D/'phase3_finalist_oof_predictions.csv.gz',index=False,compression='gzip')
pub=preds.groupby(['publication_key','material_family','variant'],dropna=False).agg(MAE=('absolute_error','mean'),n=('absolute_error','size')).reset_index()
# Publication-level bootstrap: aggregate across material subgroups before resampling.
publication=preds.groupby(['publication_key','variant']).absolute_error.mean().unstack().dropna()
publication['delta_reduced_minus_full']=publication['reduced']-publication['full']
publication.to_csv(D/'phase3_finalist_publication_paired.csv')
# Family table is descriptive; a publication can contribute to multiple material families.
wide=pub.pivot(index=['publication_key','material_family'],columns='variant',values='MAE').dropna().reset_index()
wide['delta_reduced_minus_full']=wide['reduced']-wide['full']
family=wide.groupby('material_family').agg(publications=('publication_key','size'),full_MAE=('full','mean'),reduced_MAE=('reduced','mean'),mean_delta=('delta_reduced_minus_full','mean')).reset_index().sort_values('publications',ascending=False)
family.to_csv(D/'phase3_finalist_family_paired.csv',index=False)
rng=np.random.default_rng(20261118)
delta=publication.delta_reduced_minus_full.to_numpy();n=len(delta)
boot=np.empty(20000)
for j in range(len(boot)):boot[j]=delta[rng.integers(0,n,n)].mean()
summary=pd.DataFrame([{'publications':n,'mean_full_MAE':publication.full.mean(),'mean_reduced_MAE':publication.reduced.mean(),'mean_delta_reduced_minus_full':delta.mean(),'CI95_low':np.quantile(boot,.025),'CI95_high':np.quantile(boot,.975),'bootstrap_probability_reduced_better':(boot<0).mean(),'publications_reduced_better':(delta<0).sum(),'publications_full_better':(delta>0).sum()}])
summary.to_csv(D/'phase3_finalist_bootstrap_summary.csv',index=False)
pd.DataFrame(fold_metrics).to_csv(D/'phase3_finalist_fold_metrics.csv',index=False)
print(summary.to_string(index=False));print(family.to_string(index=False))
