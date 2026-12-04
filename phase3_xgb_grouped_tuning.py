from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error,r2_score
from xgboost import XGBRegressor
D=Path(__file__).parent
num=['ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa']
cat=['environment_canonical','material_family_canonical','manufacturing_method']
cols=['split_policy','publication_key','ln_dadN']+num+cat
df=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
df=df[df.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy()
df['frequency_Hz']=np.log1p(df['frequency_Hz'])
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='Unknown')),('enc',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
configs=[('baseline',180,4,.06,1,1),('shallower',240,3,.06,3,1),('regularized',240,4,.045,5,3),('deeper',180,5,.05,3,2)]
rows=[]
for fold,(itr,iva) in enumerate(GroupKFold(n_splits=5).split(df,groups=df.publication_key),1):
 a,b=df.iloc[itr],df.iloc[iva]
 xa=pre.fit_transform(a[num+cat]);xb=pre.transform(b[num+cat]);ya=a.ln_dadN.to_numpy();yb=b.ln_dadN.to_numpy()
 pubs=b.publication_key.to_numpy()
 for name,estimators,depth,lr,min_child,reg in configs:
  m=XGBRegressor(n_estimators=estimators,max_depth=depth,learning_rate=lr,min_child_weight=min_child,reg_lambda=reg,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42)
  m.fit(xa,ya);pred=m.predict(xb)
  pg=pd.DataFrame({'pub':pubs,'err':abs(pred-yb)}).groupby('pub').err.mean()
  rows.append(dict(config=name,fold=fold,n=len(yb),publications=len(pg),R2=r2_score(yb,pred),MAE=mean_absolute_error(yb,pred),publication_mean_MAE=pg.mean(),publication_median_MAE=pg.median(),worst_publication_MAE=pg.max()))
 print('completed fold',fold,flush=True)
r=pd.DataFrame(rows);r.to_csv(D/'phase3_xgb_tuning_fold_metrics.csv',index=False)
s=r.groupby('config').agg(mean_R2=('R2','mean'),sd_R2=('R2','std'),worst_fold_R2=('R2','min'),mean_observation_MAE=('MAE','mean'),mean_publication_MAE=('publication_mean_MAE','mean'),worst_publication_MAE=('worst_publication_MAE','max')).reset_index().sort_values('mean_publication_MAE')
s.to_csv(D/'phase3_xgb_tuning_summary.csv',index=False)
print(s.to_string(index=False))
