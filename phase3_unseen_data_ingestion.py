"""Conservative automatic harmonization of new FCGR tabular data.
Only documented aliases and units are accepted. Unknowns are rejected or flagged.
Usage: python phase3_unseen_data_ingestion.py input.csv --model phase3_reduced_xgb_final_training_pool.joblib --out predictions.csv
"""
import argparse,re,json
from pathlib import Path
import numpy as np,pandas as pd,joblib

ALIASES={
 'delta_k':['delta_k','deltak','dk','stress_intensity_range','stress_intensity_factor_range','delta k','deltaK_MPa_sqrt_m'],
 'ln_deltaK':['ln_delta_k','ln_deltak','log_e_delta_k'],
 'R_ratio':['r_ratio','stress_ratio','load_ratio','r'],
 'temperature_C':['temperature_c','temp_c','temperature_deg_c','test_temperature_c','temperature_f','temperature_k'],
 'frequency_Hz':['frequency_hz','frequency','test_frequency_hz','freq_hz','frequency_khz'],
 'environment_canonical':['environment_canonical','environment','test_environment','medium'],
 'material_family_canonical':['material_family_canonical','material_family','alloy_family','material','alloy'],
 'manufacturing_method':['manufacturing_method','manufacturing_process','process','production_method','fabrication_method']}
CATEGORIES={'material_family_canonical':{'steel':'Steel','aisi 4330':'Steel','aisi 4340':'Steel','aluminum':'Aluminum alloy','aluminium':'Aluminum alloy','aluminum alloy':'Aluminum alloy','titanium':'Titanium alloy','titanium alloy':'Titanium alloy','nickel':'Nickel alloy','nickel alloy':'Nickel alloy','inconel 718':'Nickel alloy','metallic glass':'Metallic glass','cobalt alloy':'Cobalt alloy','multi-principal element alloy':'Multi-principal element alloy'},'environment_canonical':{'ambient air':'air','laboratory air':'air','air':'air','vacuum':'vacuum','seawater':'seawater','hydrogen':'hydrogen'},'manufacturing_method':{'laser powder bed fusion':'L-PBF','lpbf':'L-PBF','l-pbf':'L-PBF','electron beam powder bed fusion':'E-PBF','e-pbf':'E-PBF','wire directed energy deposition':'W-DED','w-ded':'W-DED','powder directed energy deposition':'P-DED','p-ded':'P-DED','wrought/welded':'Wrought / welded','wrought':'Wrought / welded','unknown':'Unknown'}}
def norm(s):return re.sub(r'[^a-z0-9]+','_',str(s).strip().lower()).strip('_')
def load(path):
 p=Path(path)
 if p.suffix.lower() in ('.xlsx','.xls'):return pd.read_excel(p)
 if p.suffix.lower()=='.csv':return pd.read_csv(p)
 raise ValueError('Only CSV and XLSX/XLS supported')
def run(df,model,delta_k_unit=None,strict=True):
 if delta_k_unit not in ('MPa_sqrt_m','ksi_sqrt_in',None):raise ValueError('delta_k_unit must be MPa_sqrt_m or ksi_sqrt_in')
 if df.empty:raise ValueError('Empty input dataset')
 if len({norm(c) for c in df.columns})!=len(df.columns):raise ValueError('Duplicate normalized column names')
 aliases={k:[norm(x) for x in v] for k,v in ALIASES.items()}
 incoming={norm(c):c for c in df.columns}
 found={}; warnings=[]
 for canonical,names in aliases.items():
  matches=list(dict.fromkeys(incoming[n] for n in names if n in incoming))
  if len(matches)>1:raise ValueError(f'Ambiguous columns for {canonical}: {matches}; remove duplicate mappings')
  if matches:found[canonical]=matches[0]
 if 'ln_deltaK' in found and 'delta_k' in found:raise ValueError('Supply either delta K or ln delta K, not both')
 if 'ln_deltaK' not in found and 'delta_k' not in found:raise ValueError('Missing Delta K or ln Delta K')
 if 'delta_k' in found and norm(found['delta_k'])=='deltak_mpa_sqrt_m':
  if delta_k_unit not in (None,'MPa_sqrt_m'):raise ValueError('Conflicting Delta K units')
  delta_k_unit='MPa_sqrt_m'
 if 'delta_k' in found and not delta_k_unit:raise ValueError('Delta K units must be declared explicitly (--delta-k-unit MPa_sqrt_m or ksi_sqrt_in)')
 out=pd.DataFrame(index=df.index)
 if 'delta_k' in found:
  v=pd.to_numeric(df[found['delta_k']],errors='coerce')
  if delta_k_unit=='ksi_sqrt_in':v=v*1.098843 # 1 ksi sqrt(in) = 1.098843 MPa sqrt(m)
  out['ln_deltaK']=np.log(v.where(v>0))
 else:out['ln_deltaK']=pd.to_numeric(df[found['ln_deltaK']],errors='coerce')
 for key in ('R_ratio','temperature_C','frequency_Hz'):
  if key in found:
   v=pd.to_numeric(df[found[key]],errors='coerce')
   n=norm(found[key]);
   if key=='temperature_C' and n.endswith('_f'):v=(v-32)*5/9
   if key=='temperature_C' and n.endswith('_k'):v=v-273.15
   if key=='frequency_Hz' and n.endswith('_khz'):v=v*1000
   out[key]=v
  else:out[key]=np.nan;warnings.append(f'{key}: absent; training-fitted imputation used')
 for key in ('environment_canonical','material_family_canonical','manufacturing_method'):
  if key not in found:out[key]='Unknown';warnings.append(f'{key}: absent; set to Unknown')
  else:
   raw=df[found[key]].fillna('Unknown').astype(str).str.strip()
   out[key]=raw.map(lambda v:CATEGORIES[key].get(v.lower(),v))
 if np.isinf(out[['ln_deltaK','R_ratio','temperature_C','frequency_Hz']].to_numpy(dtype=float)).any():raise ValueError('Infinite numeric input')
 if out['ln_deltaK'].isna().any():raise ValueError('Missing, nonnumeric, or nonpositive Delta K values; cannot predict')
 if (out['frequency_Hz'].dropna()<0).any():raise ValueError('Frequency cannot be negative')
 if ((out['R_ratio'].dropna()>=1)|(out['R_ratio'].dropna()<-10)).any():warnings.append('Unusual stress ratios detected; review inputs')
 if out['temperature_C'].dropna().between(-273.15,3000).sum()!=out['temperature_C'].notna().sum():raise ValueError('Temperature outside plausible bounds')
 fitted=model.named_steps['preprocess'].named_transformers_['cat'].named_steps['enc']
 for key,cats in zip(('environment_canonical','material_family_canonical','manufacturing_method'),fitted.categories_):
  unknown=~out[key].isin(cats)
  if unknown.any():
   vals=out.loc[unknown,key].value_counts().to_dict()
   warnings.append(f'{key}: unsupported labels {vals}; encoder would otherwise silently encode zeros')
   if strict:raise ValueError(warnings[-1]+'; correct labels or use --allow-unknown (flagged only)')
 # Raw frequency is transformed before the saved model; its column name remains frequency_Hz.
 out['frequency_Hz']=np.log1p(out['frequency_Hz'])
 preds=model.predict(out[list(model.feature_names_in_)])
 with np.errstate(over='ignore',under='ignore'):
  rates=np.exp(preds)
 if not np.isfinite(preds).all() or not np.isfinite(rates).all() or (rates<=0).any():raise ValueError('Invalid predicted crack growth rate')
 result=df.copy();result['pred_ln_dadN']=preds;result['pred_dadN']=rates
 result['prediction_warning']='; '.join(warnings) if warnings else ''
 return result,out,warnings

def main():
 ap=argparse.ArgumentParser();ap.add_argument('input');ap.add_argument('--model',default='phase3_reduced_xgb_final_training_pool.joblib');ap.add_argument('--out',default='phase3_unseen_predictions.csv');ap.add_argument('--delta-k-unit',choices=['MPa_sqrt_m','ksi_sqrt_in']);ap.add_argument('--allow-unknown',action='store_true');a=ap.parse_args()
 result,features,warnings=run(load(a.input),joblib.load(a.model),a.delta_k_unit,not a.allow_unknown)
 result.to_csv(a.out,index=False);print(json.dumps({'rows':len(result),'output':a.out,'warnings':warnings},indent=2))
if __name__=='__main__':main()
