from __future__ import annotations
import csv, io, json, os, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import httpx
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE=Path(__file__).resolve().parents[1]
DATA_ROOT=Path(os.getenv('GESTUREGROOVE_DATA_DIR',str(BASE)))
DATA=DATA_ROOT/'dataset'/'samples.jsonl'; MODEL=DATA_ROOT/'trained_models'/'gesture_model.joblib'; METRICS=DATA_ROOT/'trained_models'/'metrics.json'
DATA.parent.mkdir(parents=True,exist_ok=True); MODEL.parent.mkdir(parents=True,exist_ok=True)
LABELS={'OPEN_PALM','THUMBS_UP','TWO_FINGERS','SWIPE_LEFT','SWIPE_RIGHT','PINCH'}
app=FastAPI(title='GestureGroove API',version='1.0.0',description='Custom hand gesture dataset, training, and inference API.')
origins=os.getenv('CORS_ORIGINS','http://localhost:5173,http://127.0.0.1:5173').split(',')
origins=[('https://'+x.strip() if '://' not in x.strip() else x.strip()) for x in origins if x.strip()]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=False,allow_methods=['*'],allow_headers=['*'])

class SampleIn(BaseModel):
    label:str
    landmarks:list[dict[str,float]]
    sequence:list[float]=Field(default_factory=list)
    session_id:str='default'
    @field_validator('label')
    @classmethod
    def valid_label(cls,v):
        v=v.upper()
        if v not in LABELS: raise ValueError('Unsupported gesture label')
        return v
    @field_validator('landmarks')
    @classmethod
    def valid_points(cls,v):
        if len(v)!=21: raise ValueError('Exactly 21 hand landmarks are required')
        if any(not all(k in p and np.isfinite(p[k]) for k in ('x','y','z')) for p in v): raise ValueError('Landmarks must contain finite x, y, and z values')
        if any(abs(p[k])>10 for p in v for k in ('x','y','z')): raise ValueError('Landmark coordinates are outside the supported range')
        return v

class PredictIn(BaseModel):
    landmarks:list[dict[str,float]]
    sequence:list[float]=Field(default_factory=list)
    confidence_threshold:float=Field(default=.78,ge=0,le=1)
    metadata:dict[str,Any]=Field(default_factory=dict)
    @field_validator('landmarks')
    @classmethod
    def valid_points(cls,v): return SampleIn.valid_points(v)

def feature(points,sequence=None):
    a=np.asarray([[p['x'],p['y'],p['z']] for p in points],dtype=float)
    if a.shape!=(21,3) or not np.isfinite(a).all(): raise ValueError('Invalid landmarks')
    a=a-a[0]; scale=float(np.max(np.linalg.norm(a[:,:2],axis=1)))
    if scale<1e-5: raise ValueError('Degenerate hand landmarks')
    a=a/scale
    # Fixed-width temporal signature; static gestures get a zero motion vector.
    seq=np.asarray(sequence or [],dtype=float)
    if not np.isfinite(seq).all(): raise ValueError('Invalid temporal sequence')
    if len(seq)>1:
        motion=float(np.clip((seq[-1]-seq[0])/max(scale,.04),-5,5))
        velocity=float(np.clip(np.mean(np.diff(seq))/max(scale,.04),-5,5))
    else: motion=velocity=0.
    return np.concatenate([a.flatten(),[motion,velocity]])

def read_samples():
    if not DATA.exists(): return []
    out=[]
    for line in DATA.read_text(encoding='utf8').splitlines():
        try: out.append(json.loads(line))
        except json.JSONDecodeError: continue
    return out
def write_samples(items): DATA.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in items),encoding='utf8')
def model_loaded():
    try:return joblib.load(MODEL) if MODEL.exists() else None
    except Exception:return None

@app.get('/health')
def health(): return {'status':'ok','model_exists':MODEL.exists(),'dataset_samples':len(read_samples())}

@app.post('/dataset',status_code=201)
def add_sample(item:SampleIn):
    record={'id':str(uuid.uuid4()),'label':item.label,'landmarks':item.landmarks,'sequence':item.sequence,'session_id':item.session_id,'created_at':datetime.now(timezone.utc).isoformat()}
    with DATA.open('a',encoding='utf8') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
    return {'id':record['id'],'label':record['label'],'total':len(read_samples())}

@app.get('/dataset')
def dataset():
    rows=read_samples(); return {'total':len(rows),'samples':rows,'by_label':{label:sum(r['label']==label for r in rows) for label in sorted(LABELS)}}

@app.delete('/dataset')
def delete_dataset(): write_samples([]); return {'status':'deleted','total':0}

@app.delete('/dataset/{sample_id}')
def delete_sample(sample_id:str):
    rows=read_samples(); kept=[r for r in rows if r.get('id')!=sample_id]
    if len(kept)==len(rows): raise HTTPException(404,'Sample not found')
    write_samples(kept); return {'status':'deleted','total':len(kept)}

@app.get('/dataset/export')
def export_dataset():
    rows=read_samples(); stream=io.StringIO(); writer=csv.writer(stream); writer.writerow(['id','label','session_id','landmarks_json','sequence_json','created_at'])
    for r in rows:writer.writerow([r['id'],r['label'],r.get('session_id',''),json.dumps(r['landmarks']),json.dumps(r.get('sequence',[])),r.get('created_at','')])
    stream.seek(0); return StreamingResponse(iter([stream.getvalue()]),media_type='text/csv',headers={'Content-Disposition':'attachment; filename=gesturegroove-dataset.csv'})

@app.post('/predict')
def predict(item:PredictIn):
    clf=model_loaded()
    if clf is None: raise HTTPException(409,'No trained model found. Collect samples and train a model first.')
    try:
        x=feature(item.landmarks,item.sequence).reshape(1,-1); probs=clf.predict_proba(x)[0]; idx=int(np.argmax(probs)); label=str(clf.classes_[idx]); confidence=float(probs[idx])
    except Exception as exc: raise HTTPException(422,f'Could not classify landmarks: {exc}')
    accepted=label if confidence>=item.confidence_threshold else None
    return {'gesture':accepted,'candidate':label,'confidence':confidence,'metadata':item.metadata}

@app.get('/model/status')
def model_status():
    metrics={}
    if METRICS.exists():
        try:metrics=json.loads(METRICS.read_text(encoding='utf8'))
        except Exception:pass
    return {'exists':MODEL.exists(),'metrics':metrics or None,'trained_at':metrics.get('trained_at')}

class TrainIn(BaseModel): classifier:str='random_forest'

@app.post('/model/train')
def train(item:TrainIn):
    if item.classifier not in {'random_forest','svm','mlp'}: raise HTTPException(422,'classifier must be random_forest, svm, or mlp')
    rows=read_samples()
    if len(rows)<30: raise HTTPException(400,f'Insufficient data: {len(rows)} samples. Collect at least 30 samples before training.')
    labels=[r['label'] for r in rows]; unique=sorted(set(labels))
    if len(unique)<2: raise HTTPException(400,'At least two distinct gesture labels are required.')
    counts={l:labels.count(l) for l in unique}
    if min(counts.values())<5: raise HTTPException(400,'Collect at least 5 samples for every label included in training; 20 or more is recommended.')
    try:X=np.vstack([feature(r['landmarks'],r.get('sequence',[])) for r in rows])
    except Exception as exc: raise HTTPException(422,f'Dataset contains invalid samples: {exc}')
    y=np.asarray(labels); groups=np.asarray([r.get('session_id') or r.get('id') for r in rows])
    # Group by session where possible; fall back to stratification if one session dominates.
    try:
        if len(set(groups))>=2:
            split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42); tr,te=next(split.split(X,y,groups))
            if len(set(y[tr]))<2 or len(set(y[te]))<1: raise ValueError('bad group split')
        else: raise ValueError('single session')
    except Exception:
        try:tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=42,stratify=y)
        except ValueError: raise HTTPException(400,'Not enough samples per class for a meaningful train/test split. Collect more examples.')
    estimators={'random_forest':RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,min_samples_leaf=1), 'svm':make_pipeline(StandardScaler(),SVC(C=3,probability=True,class_weight='balanced',random_state=42)), 'mlp':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(128,64),max_iter=700,early_stopping=True,random_state=42))}
    clf=estimators[item.classifier]
    try:clf.fit(X[tr],y[tr]);pred=clf.predict(X[te]);acc=float(accuracy_score(y[te],pred))
    except Exception as exc: raise HTTPException(500,f'Model training failed: {exc}')
    report=classification_report(y[te],pred,labels=unique,output_dict=True,zero_division=0)
    metrics={'classifier':item.classifier,'accuracy':acc,'train_samples':int(len(tr)),'test_samples':int(len(te)),'labels':unique,'class_counts':counts,'classification_report':report,'confusion_matrix':confusion_matrix(y[te],pred,labels=unique).tolist(),'confusion_labels':unique,'split':'session_grouped' if len(set(groups))>=2 else 'stratified_sample','trained_at':datetime.now(timezone.utc).isoformat()}
    joblib.dump(clf,MODEL);METRICS.write_text(json.dumps(metrics,indent=2),encoding='utf8')
    return {'exists':True,'metrics':metrics,'trained_at':metrics['trained_at']}

@app.post('/control')
async def control(payload:dict[str,Any]):
    """Optional backend proxy. Access token is supplied per request and never persisted."""
    token=payload.get('access_token'); action=payload.get('action'); gesture=payload.get('gesture')
    if not token: raise HTTPException(401,'A Spotify access token is required.')
    routes={'play':('PUT','/me/player/play'),'pause':('PUT','/me/player/pause'),'next':('POST','/me/player/next'),'previous':('POST','/me/player/previous')}
    if action not in routes: raise HTTPException(422,'Supported actions: play, pause, next, previous. Spotify has no mute endpoint.')
    method,path=routes[action]
    async with httpx.AsyncClient(timeout=10) as client:r=await client.request(method,'https://api.spotify.com/v1'+path,headers={'Authorization':f'Bearer {token}'})
    if r.status_code==204:return {'status':'success','action':action,'gesture':gesture,'message':'Spotify accepted the command.'}
    try: detail=r.json().get('error',{}).get('message') or r.text
    except Exception:detail=r.text
    raise HTTPException(r.status_code,f'Spotify rejected the command: {detail}')

@app.get('/model/metrics')
def get_metrics():
    if not METRICS.exists(): raise HTTPException(404,'No training metrics available.')
    return json.loads(METRICS.read_text(encoding='utf8'))

# Railway's single-service deployment serves the compiled React app from FastAPI.
# API routes above take precedence; the HTML mount serves the SPA at `/`.
STATIC_DIR=Path(__file__).resolve().parents[1]/'static'
if (STATIC_DIR/'index.html').exists():
    app.mount('/',StaticFiles(directory=STATIC_DIR,html=True),name='frontend')
