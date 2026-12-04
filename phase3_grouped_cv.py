"""Five-fold publication-grouped CV on TRAINING pool only. No validation/test used for fitting."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge,BayesianRidge
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from xgboost import XGBRegressor
D=Path(__file__).parent
cols=['split_policy','publication_key','curve_key','ln_dadN','ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa','environment_canonical','material_family_canonical','manufacturing_method']
df=pd.read_csv(D/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
df=df[df.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy()
assert df.publication_key.notna().all()
sets={'A_deltaK_only':(['ln_deltaK'],[]),'B_loading_testing':(['ln_deltaK','R_ratio','temperature_C','frequency_Hz'],['environment_canonical']),'C_full_material':(['ln_deltaK','R_ratio','temperature_C','frequency_Hz','young_modulus_GPa','yield_strength_MPa','UTS_MPa'],['environment_canonical','material_family_canonical','manufacturing_method'])}
folds=list(GroupKFold(n_splits=5).split(df,groups=df.publication_key))
rows=[]
for label,(num,cat) in sets.items():
 for fold,(itr,iva) in enumerate(folds,1):
  a=df.iloc[itr];b=df.iloc[iva]
  pre=ColumnTransformer([('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num)]+([('category',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)] if cat else []),sparse_threshold=0)
  xa=pre.fit_transform(a[num+cat]);xb=pre.transform(b[num+cat]);ya=a.ln_dadN.to_numpy();yb=b.ln_dadN.to_numpy()
  for name,model in [('Ridge',Ridge(alpha=10)),('Bayesian evidence',BayesianRidge()),('XGBoost',XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.06,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42))]:
   model.fit(xa,ya);p=model.predict(xb)
   rows.append({'feature_set':label,'model':name,'fold':fold,'n_validation':len(b),'n_publications':b.publication_key.nunique(),'R2_ln':r2_score(yb,p),'RMSE_ln':np.sqrt(mean_squared_error(yb,p)),'MAE_ln':mean_absolute_error(yb,p)})
   print(label,fold,name,round(rows[-1]['R2_ln'],3),flush=True)
  pd.DataFrame(rows).to_csv(D/'phase3_grouped_cv_fold_metrics.csv',index=False)
r=pd.DataFrame(rows)
r.groupby(['feature_set','model']).agg(mean_R2=('R2_ln','mean'),std_R2=('R2_ln','std'),mean_RMSE=('RMSE_ln','mean'),mean_MAE=('MAE_ln','mean'),worst_R2=('R2_ln','min')).reset_index().to_csv(D/'phase3_grouped_cv_summary.csv',index=False)
