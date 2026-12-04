from pathlib import Path
import joblib,numpy as np,pandas as pd
from phase3_unseen_data_ingestion import run
P=Path(__file__).resolve().parents[1]
def test_actual_model():
    m=joblib.load(P/'phase3_reduced_xgb_final_training_pool.joblib')
    d=pd.read_csv(P/'phase3_am2022_metadata_augmented_no_overwrite.csv.gz',low_memory=False)
    d=d[d.split_policy.str.endswith('train_pool')].dropna(subset=list(m.feature_names_in_)).head(100)
    assert len(d)==100
    x=d[list(m.feature_names_in_)].copy()
    expected=x.copy(); expected.frequency_Hz=np.log1p(expected.frequency_Hz)
    result,_,_=run(x,m)
    np.testing.assert_array_equal(result.pred_ln_dadN,m.predict(expected))
    assert (result.pred_dadN>0).all()
