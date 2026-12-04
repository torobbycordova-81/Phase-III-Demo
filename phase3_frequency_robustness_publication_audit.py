"""Training-pool-only, publication-grouped CV. Compare raw and ln(1+f) XGBoost; corrected linear models."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,BayesianRidge
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from xgboost import XGBRegressor
D=Path(__file__).parent
cols=['split_policy','publication_key','curve_key','ln_dadN','ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa','environment_canonical','material_family_canonical','manufacturing_method']
df=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
df=df[df.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy()
num=['ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa'];cat=['environment_canonical','material_family_canonical','manufacturing_method']
# preserve raw frequency and transform only the nonnegative, finite Hz readings
assert (df.frequency_Hz.dropna()>=0).all()
rows=[];pubrows=[]
for fold,(itr,iva) in enumerate(GroupKFold(n_splits=5).split(df,groups=df.publication_key),1):
 a=df.iloc[itr];b=df.iloc[iva];ya=a.ln_dadN.to_numpy();yb=b.ln_dadN.to_numpy()
 for freqmode in ['raw','ln1p']:
  aa=a[num+cat].copy();bb=b[num+cat].copy()
  if freqmode=='ln1p':
   aa['frequency_Hz']=np.log1p(aa.frequency_Hz);bb['frequency_Hz']=np.log1p(bb.frequency_Hz)
  pre=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num),('category',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
  xa=pre.fit_transform(aa);xb=pre.transform(bb)
  models=[('XGBoost',XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42))]
  if freqmode=='ln1p':models.extend([('Ridge',Ridge(alpha=10)),('Bayesian evidence',BayesianRidge())])
  for name,model in models:
   model.fit(xa,ya);p=model.predict(xb)
   rows.append(dict(fold=fold,model=name,frequency=freqmode,n=len(b),n_publications=b.publication_key.nunique(),R2_ln=r2_score(yb,p),RMSE_ln=np.sqrt(mean_squared_error(yb,p)),MAE_ln=mean_absolute_error(yb,p)))
   for pub,idx in b.reset_index(drop=True).groupby('publication_key').indices.items():
    yy=yb[idx];pp=p[idx];pubrows.append(dict(fold=fold,model=name,frequency=freqmode,publication_key=pub,n=len(idx),n_curves=b.iloc[idx].curve_key.nunique(),MAE_ln=mean_absolute_error(yy,pp),RMSE_ln=np.sqrt(mean_squared_error(yy,pp)),R2_ln=r2_score(yy,pp) if len(idx)>1 and np.var(yy)>0 else np.nan,median_frequency_Hz=b.iloc[idx].frequency_Hz.median(),material=b.iloc[idx].material_family_canonical.mode().iloc[0] if b.iloc[idx].material_family_canonical.notna().any() else 'Unknown'))
   print(fold,freqmode,name,round(rows[-1]['R2_ln'],4),flush=True)
 pd.DataFrame(rows).to_csv(D/'phase3_frequency_robustness_fold_metrics.csv',index=False)
 pd.DataFrame(pubrows).to_csv(D/'phase3_frequency_robustness_publication_metrics.csv',index=False)
r=pd.DataFrame(rows);p=pd.DataFrame(pubrows)
r.groupby(['model','frequency']).agg(mean_fold_R2=('R2_ln','mean'),sd_fold_R2=('R2_ln','std'),worst_fold_R2=('R2_ln','min'),mean_fold_MAE=('MAE_ln','mean')).reset_index().to_csv(D/'phase3_frequency_robustness_summary.csv',index=False)
p.groupby(['model','frequency']).agg(n_publications=('publication_key','nunique'),publication_macro_MAE=('MAE_ln','mean'),publication_median_MAE=('MAE_ln','median'),publication_macro_RMSE=('RMSE_ln','mean')).reset_index().to_csv(D/'phase3_frequency_robustness_publication_summary.csv',index=False)
