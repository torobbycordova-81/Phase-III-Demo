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
x=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
x=x[x.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy().reset_index(drop=True)
x['frequency_Hz']=np.log1p(x['frequency_Hz'].clip(lower=0))
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='Unknown')),('enc',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
configs={'baseline':dict(n_estimators=180,max_depth=4,learning_rate=.06,min_child_weight=1,reg_lambda=1),'shallower':dict(n_estimators=240,max_depth=3,learning_rate=.06,min_child_weight=3,reg_lambda=1)}
rows=[]
for fold,(it,iv) in enumerate(GroupKFold(n_splits=5).split(x,groups=x.publication_key),1):
 a,b=x.iloc[it],x.iloc[iv]
 xa=pre.fit_transform(a[num+cat]); xb=pre.transform(b[num+cat]); y=a.ln_dadN.to_numpy(); true=b.ln_dadN.to_numpy()
 for name,params in configs.items():
  model=XGBRegressor(**params,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42)
  model.fit(xa,y); p=model.predict(xb)
  rows.append(pd.DataFrame({'config':name,'fold':fold,'publication_key':b.publication_key.to_numpy(),'material_family':b.material_family_canonical.fillna('Unknown').to_numpy(),'y_true':true,'y_pred':p,'absolute_error':np.abs(true-p),'residual':true-p}))
 print('fold',fold,'done',flush=True)
r=pd.concat(rows,ignore_index=True)
r.to_csv(D/'phase3_selected_xgb_oof_predictions.csv.gz',index=False,compression='gzip')
pub=r.groupby(['config','publication_key'],dropna=False).agg(n=('absolute_error','size'),MAE=('absolute_error','mean'),RMSE=('residual',lambda z:np.sqrt(np.mean(z*z))),material_family=('material_family',lambda z:z.mode().iat[0] if len(z.mode()) else 'Unknown')).reset_index()
pub.to_csv(D/'phase3_selected_xgb_publication_errors.csv',index=False)
fam=pub.groupby(['config','material_family']).agg(publications=('publication_key','nunique'),mean_pub_MAE=('MAE','mean'),median_pub_MAE=('MAE','median'),mean_pub_RMSE=('RMSE','mean')).reset_index()
fam.to_csv(D/'phase3_selected_xgb_family_comparison.csv',index=False)
wide=pub.pivot(index='publication_key',columns='config',values='MAE').dropna()
wide['improvement_MAE']=wide['baseline']-wide['shallower'];wide.sort_values('improvement_MAE').to_csv(D/'phase3_selected_xgb_publication_improvements.csv')
print(fam.to_string(index=False));print('improved publications',int((wide.improvement_MAE>0).sum()),'of',len(wide));print('overall pub mean',pub.groupby('config').MAE.mean())
