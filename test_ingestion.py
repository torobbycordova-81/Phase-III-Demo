import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase3_unseen_data_ingestion import run

class Model:
    feature_names_in_=['ln_deltaK','R_ratio','temperature_C','frequency_Hz','environment_canonical','material_family_canonical','manufacturing_method']
    named_steps={'preprocess':NS(named_transformers_={'cat':NS(named_steps={'enc':NS(categories_=[['air'],['Steel'],['Wrought / welded']])})})}
    def predict(self,x): return np.full(len(x),-15.)

def frame(**kw):
    return pd.DataFrame(dict(deltaK_MPa_sqrt_m=[10.],R_ratio=[.1],temperature_C=[20.],frequency_Hz=[5.],environment=['air'],material=['steel'],process=['wrought']) | kw)

def test_valid():
    result,x,_=run(frame(),Model()); assert result.pred_dadN.iloc[0]==pytest.approx(np.exp(-15)); assert x.frequency_Hz.iloc[0]==pytest.approx(np.log1p(5))
@pytest.mark.parametrize('value',[0,-1,np.inf,np.nan])
def test_bad_delta(value):
    with pytest.raises(ValueError):run(frame(deltaK_MPa_sqrt_m=[value]),Model())
@pytest.mark.parametrize('value',[-1,np.inf])
def test_bad_frequency(value):
    with pytest.raises(ValueError):run(frame(frequency_Hz=[value]),Model())
def test_empty():
    with pytest.raises(ValueError):run(frame().iloc[:0],Model())
def test_duplicate():
    with pytest.raises(ValueError):run(frame(**{'Frequency Hz':[5]}),Model())
def test_unknown():
    with pytest.raises(ValueError):run(frame(material=['unseen']),Model())
def test_units():
    a=frame().rename(columns={'deltaK_MPa_sqrt_m':'delta_k'});a.delta_k/=1.098843
    _,x,_=run(a,Model(),'ksi_sqrt_in'); assert x.ln_deltaK.iloc[0]==pytest.approx(np.log(10))
def test_bad_prediction():
    m=Model();m.predict=lambda x:np.array([1000.])
    with pytest.raises(ValueError):run(frame(),m)
