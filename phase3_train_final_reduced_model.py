from pathlib import Path
import numpy as np,pandas as pd,joblib,json
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
P=Path(__file__).parent
num=['ln_deltaK','R_ratio','temperature_C','frequency_Hz']
cat=['environment_canonical','material_family_canonical','manufacturing_method']
cols=['split_policy','publication_key','ln_dadN']+num+cat
df=pd.read_csv(P/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',usecols=cols,low_memory=False)
df=df[df.split_policy.isin(['original_AM_train_pool','new_source_train_pool'])].copy()
assert len(df)==165545,len(df)
assert (df.frequency_Hz.dropna()>=0).all()
df['frequency_Hz']=np.log1p(df['frequency_Hz'])
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='constant',fill_value='Unknown')),('enc',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)],sparse_threshold=0)
model=XGBRegressor(n_estimators=240,max_depth=3,learning_rate=.06,min_child_weight=3,reg_lambda=1,subsample=.85,colsample_bytree=.9,objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=42)
pipe=Pipeline([('preprocess',pre),('xgb',model)])
pipe.fit(df[num+cat],df.ln_dadN)
joblib.dump(pipe,P/'phase3_reduced_xgb_final_training_pool.joblib',compress=3)
meta={'training_rows':len(df),'train_publications':int(df.publication_key.nunique()),'numeric':num,'categorical':cat,'frequency_transformation':'ln(1+frequency_Hz) BEFORE pipeline','target':'ln_dadN','prediction':'exp(model output)','source':'phase3_am2022_metadata_augmented_no_overwrite.csv.gz','split':'original_AM_train_pool and new_source_train_pool only','model':'shallower XGBoost 240 trees depth 3'}
(P/'phase3_reduced_xgb_model_manifest.json').write_text(json.dumps(meta,indent=2))
print(meta)
