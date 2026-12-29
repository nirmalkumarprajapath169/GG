import json
import numpy as np
from fastapi.testclient import TestClient
from app import main

def points(offset=0.0):
    # Non-degenerate, deterministic synthetic hand-shaped coordinates.
    return [{'x':0.45+offset+(i%5)*0.012,'y':0.35+(i//5)*0.025+(i%2)*0.006,'z':i*0.001} for i in range(21)]

def test_feature_shape_and_invalid_landmarks():
    row=main.feature(points(),[.2,.3,.5])
    assert row.shape==(65,)
    assert np.isfinite(row).all()
    try: main.feature(points()[:20])
    except ValueError: pass
    else: raise AssertionError('expected invalid landmark count to fail')

def test_dataset_validation_and_prediction_without_model(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'DATA',tmp_path/'samples.jsonl')
    monkeypatch.setattr(main,'MODEL',tmp_path/'missing.joblib')
    client=TestClient(main.app)
    bad=client.post('/dataset',json={'label':'OPEN_PALM','landmarks':points()[:19]})
    assert bad.status_code==422
    good=client.post('/dataset',json={'label':'OPEN_PALM','landmarks':points(),'session_id':'a'})
    assert good.status_code==201
    assert client.get('/dataset').json()['total']==1
    pred=client.post('/predict',json={'landmarks':points()})
    assert pred.status_code==409

def test_train_and_predict_roundtrip(tmp_path,monkeypatch):
    monkeypatch.setattr(main,'DATA',tmp_path/'samples.jsonl')
    monkeypatch.setattr(main,'MODEL',tmp_path/'model.joblib')
    monkeypatch.setattr(main,'METRICS',tmp_path/'metrics.json')
    records=[]
    for label,offset in [('OPEN_PALM',0.0),('PINCH',0.18)]:
        for i in range(12):
            p=points(offset+(i%4)*.002)
            records.append({'id':f'{label}-{i}','label':label,'landmarks':p,'sequence':[],'session_id':f'{label}-session-{i%3}'})
    main.write_samples(records)
    client=TestClient(main.app)
    result=client.post('/model/train',json={'classifier':'random_forest'})
    assert result.status_code==200, result.text
    assert result.json()['metrics']['test_samples']>0
    prediction=client.post('/predict',json={'landmarks':points(),'confidence_threshold':0.0})
    assert prediction.status_code==200
    assert prediction.json()['candidate'] in {'OPEN_PALM','PINCH'}
    assert 0<=prediction.json()['confidence']<=1
