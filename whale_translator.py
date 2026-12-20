#!/usr/bin/env python3
# Whale coda acoustic translator: WAV -> features -> 6-language interpretation.
# Uses AST (AudioSet-pretrained) embeddings + linear/Ridge probes trained on this project's data.
import argparse, json, math, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import torch, joblib
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import extract_mel
from scipy.io import wavfile
from scipy.signal import resample_poly, welch, find_peaks
from transformers import ASTModel, ASTFeatureExtractor

BASE=os.path.dirname(os.path.abspath(__file__))
ONLY_AST=os.environ.get('WHALE_TRANSLATOR_NO_AST','0')=='1'
device='mps' if torch.backends.mps.is_available() else 'cpu'
_fe=None; _model=None
def load_ast():
    global _fe,_model
    if _model is None:
        _fe=ASTFeatureExtractor.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593')
        _model=ASTModel.from_pretrained('MIT/ast-finetuned-audioset-10-10-0.4593').to(device).eval()
    return _fe,_model


_cnn=None; _cnn_probe=None; _cnn_classes=None
class AudioCNN(nn.Module):
    def __init__(self,nc):
        super().__init__(); self.c1=nn.Conv2d(1,16,3,padding=1); self.c2=nn.Conv2d(16,32,3,padding=1); self.c3=nn.Conv2d(32,64,3,padding=1)
        self.pool=nn.MaxPool2d(2); self.drop=nn.Dropout(0.25); self.fc1=nn.Linear(64*4*8,64); self.fc2=nn.Linear(64,nc); self.emb=None
    def forward(self,x):
        x=F.relu(self.c1(x)); x=self.pool(x); x=F.relu(self.c2(x)); x=self.pool(x); x=F.relu(self.c3(x)); x=F.adaptive_avg_pool2d(x,(4,8))
        x=torch.flatten(x,1); h=F.relu(self.fc1(x)); self.emb=h; return self.fc2(self.drop(h))
def cnn_embed(path):
    global _cnn,_cnn_probe,_cnn_classes
    if _cnn is None:
        ck=torch.load(os.path.join(BASE,'audio_cnn_final.pt'),map_location=device,weights_only=False)
        _cnn=AudioCNN(len(ck['classes'])).to(device).eval(); _cnn.load_state_dict(ck['state_dict'])
        _cnn_probe=joblib.load(os.path.join(BASE,'cnn_probe.joblib'))['model']; _cnn_classes=[str(c) for c in ck['classes']]
    m=extract_mel.extract(path)
    with torch.inference_mode():
        _cnn(torch.tensor(m[None,None,:,:]).to(device)); return _cnn.emb.cpu().numpy()[0]

def load16(path):
    sr,x=wavfile.read(path)
    if x.ndim>1: x=x.mean(1)
    x=x.astype(np.float32)/32768.0
    if sr!=16000:
        g=math.gcd(16000,sr); x=resample_poly(x,16000//g,sr//g).astype(np.float32)
    return x

def ast_embed(path):
    fe,model=load_ast()
    x=load16(path)
    inp=fe(x,sampling_rate=16000,return_tensors='pt')['input_values'].to(device)
    with torch.inference_mode(): out=model(inp)
    return out.last_hidden_state.mean(1).cpu().numpy()[0]

def spectral_peak(path):
    sr,x=wavfile.read(path)
    if x.ndim>1: x=x.mean(1)
    x=x.astype(np.float32)
    if sr!=32000:
        g=math.gcd(32000,sr); x=resample_poly(x,32000//g,sr//g).astype(np.float32); sr=32000
    fr,P=welch(x,fs=sr,nperseg=4096,noverlap=2048,nfft=8192)
    sel=(fr>=1500)&(fr<=12000); F=fr[sel]; lp=np.log10(P[sel]+1e-9)
    pk,_=find_peaks(lp,prominence=.7,distance=max(1,int(150/(F[1]-F[0]))))
    return float(F[pk[np.argmax(lp[pk])]]) if len(pk) else float('nan')

def estimate_duration(path, padded=None):
    sr,x=wavfile.read(path)
    if x.ndim>1: x=x.mean(1)
    dur=len(x)/sr
    stem=os.path.splitext(os.path.basename(path))[0]
    if padded is None:
        padded = stem.isdigit()  # DSWP clips have 0.5s padding each side
    if padded and dur>1.0: return dur-1.0, 'padded (wav-1.0s)'
    # active envelope fallback
    env=np.abs(x.astype(np.float32)); env=np.convolve(env,np.ones(max(1,int(.005*sr)))/max(1,int(.005*sr)),'same')
    if env.max()<=0: return dur,'wav'
    idx=np.where(env>0.15*env.max())[0]
    if len(idx): return float((idx[-1]-idx[0])/sr),'active-envelope'
    return dur,'wav'

# register / social context from our decoded semantic clusters
REGISTER={'1+1+3':'social_core','4R2':'social_core','5R3':'social_core','6R':'social_core','6i':'social_core',
          '2+3':'low_addr','7i':'low_addr','8R':'low_addr','9i':'low_addr',
          '10R':'long_orn','10i':'long_orn','7D2':'long_orn','9R':'long_orn',
          '3D':'deep_fast','5R1':'deep_fast','5R2':'deep_fast',
          '4D':'shallow_mid','4R1':'shallow_mid','7D1':'shallow_mid','5-NOISE':'shallow_mid','6-NOISE':'shallow_mid',
          '8i':'shallow_mid','3R':'shallow_mid','4-NOISE':'shallow_mid'}
SOCIAL={'social_core':'social','deep_fast':'solitary','low_addr':'solitary','long_orn':'social','shallow_mid':'uncertain','unknown':'uncertain'}

STATE={'shallow':{'ru':'мелководье (≈≤10 м)','en':'shallow water (≈≤10 m)','pt':'águas rasas (≈≤10 m)','es':'aguas someras (≈≤10 m)','ar':'مياه ضحلة (≈≤10 م)','zh':'浅水区（≈≤10 米）'},
 'mid':{'ru':'переходная глубина (≈10–30 м)','en':'transitional depth (≈10–30 m)','pt':'profundidade de transição (≈10–30 m)','es':'profundidad de transición (≈10–30 m)','ar':'عمق انتقالي (≈10–30 م)','zh':'过渡深度（≈10–30 米）'},
 'deep':{'ru':'глубоководное состояние (≈>30 м)','en':'deep-water state (≈>30 m)','pt':'estado profundo (≈>30 m)','es':'estado profundo (≈>30 m)','ar':'حالة عميقة (≈>30 م)','zh':'深水状态（≈>30 米）'},
 'unknown':{'ru':'неопределимо','en':'undetermined','pt':'indeterminado','es':'indeterminado','ar':'غير محدد','zh':'未确定'}}
VOWEL={'a':{'ru':'a-подобный (глубоководный)','en':"a-like (deep-water)",'pt':"semelhante a 'a' (profundo)",'es':"similar a 'a' (profundo)",'ar':'شبيه بالـ a (عميق)','zh':'类似 a（深水）'},
 'i':{'ru':'i-подобный (мелководный)','en':"i-like (shallow)",'pt':"semelhante a 'i' (raso)",'es':"similar a 'i' (someros)",'ar':'شبيه بالـ i (ضحل)','zh':'类似 i（浅水）'},
 'mixed':{'ru':'смешанный/переходный','en':'mixed/transitional','pt':'misto/transição','es':'mixto/transición','ar':'مختلط/انتقالي','zh':'混合/过渡'},
 'unknown':{'ru':'неопределим','en':'undetermined','pt':'indeterminado','es':'indeterminado','ar':'غير محدد','zh':'未确定'}}
DIR={'down':{'ru':'погружается (спуск)','en':'descending (diving)','pt':'a descer (descida)','es':'descendiendo (inmersión)','ar':'هابط (غوص)','zh':'下降（俯冲）'},
 'up':{'ru':'всплывает (подъём)','en':'ascending (surfacing)','pt':'a subir (subida)','es':'ascendiendo (emersión)','ar':'صاعد (طفو)','zh':'上升（上浮）'},
 'level':{'ru':'ровное движение / неопределённо','en':'level / uncertain','pt':'movimento nivelado / incerto','es':'movimiento nivelado / incierto','ar':'حركة مستوية / غير مؤكدة','zh':'平缓/不确定'},
 'unknown':{'ru':'неопределимо','en':'undetermined','pt':'indeterminado','es':'indeterminado','ar':'غير محدد','zh':'未确定'}}
REG={'social_core':{'ru':'социальное ядро (контакт/обмен)','en':'social core (contact/exchange)','pt':'núcleo social (contacto/intercâmbio)','es':'núcleo social (contacto/intercambio)','ar':'النواة الاجتماعية (تواصل/تبادل)','zh':'社交核心（联系/交流）'},
 'deep_fast':{'ru':'глубокий быстрый спуск','en':'deep fast descent','pt':'descida profunda e rápida','es':'descenso profundo y rápido','ar':'هبوط عميق وسريع','zh':'深而快的俯冲'},
 'long_orn':{'ru':'длинный поверхностный орнаментированный','en':'long shallow ornamented','pt':'longo, raso e ornamentado','es':'largo, somero y ornamentado','ar':'طويل سطحي مزخرف','zh':'长而浅的装饰性'},
 'low_addr':{'ru':'низкоадресный (редкий отклик)','en':'low-addressivity (rare response)','pt':'baixa addressividade (resposta rara)','es':'baja direccionalidad (respuesta rara)','ar':'منخفض الاستهداف (استجابة نادرة)','zh':'低回应率（少被回应）'},
 'shallow_mid':{'ru':'поверхностный/смешанный регистр','en':'shallow/mixed register','pt':'registo raso/misto','es':'registro somero/mixto','ar':'سجل سطحي/مختلط','zh':'浅水/混合语域'},
 'unknown':{'ru':'неизвестный регистр','en':'unknown register','pt':'registo desconhecido','es':'registro desconocido','ar':'سجل غير معروف','zh':'未知语域'}}
SOC={'social':{'ru':'вероятно социальное взаимодействие/контакт','en':'likely social interaction/contact','pt':'provavelmente interação/contacto social','es':'probablemente interacción/contacto social','ar':'على الأرجح تفاعل/تواصل اجتماعي','zh':'可能是社交互动/联系'},
 'solitary':{'ru':'вероятно одиночное/форгажное поведение','en':'likely solitary/foraging behaviour','pt':'provavelmente comportamento solitário/de forrageamento','es':'probablemente comportamiento solitario/de forrajeo','ar':'على الأرجح سلوك فردي/بحث عن الطعام','zh':'可能是独处/觅食行为'},
 'uncertain':{'ru':'не определён (нет метаданных)','en':'not determined (no metadata)','pt':'não determinado (sem metadados)','es':'no determinado (sin metadatos)','ar':'غير محدد (لا توجد بيانات وصفية)','zh':'未确定（无元数据）'}}
TPL={'ru':'Состояние: {state}; гласноподобный оттенок: {vowel}; движение: {dir}; тип коды: {ctype} (уверенность {conf}%); регистр: {reg}; социальный контекст: {social}. {disclaimer}',
 'en':'State: {state}; vowel-like quality: {vowel}; movement: {dir}; coda type: {ctype} (confidence {conf}%); register: {reg}; social context: {social}. {disclaimer}',
 'pt':'Estado: {state}; qualidade vocálica: {vowel}; movimento: {dir}; tipo de coda: {ctype} (confiança {conf}%); registro: {reg}; contexto social: {social}. {disclaimer}',
 'es':'Estado: {state}; calidad vocálica: {vowel}; movimiento: {dir}; tipo de coda: {ctype} (confianza {conf}%); registro: {reg}; contexto social: {social}. {disclaimer}',
 'ar':'الحالة: {state}؛ السمة الصوتية: {vowel}؛ الحركة: {dir}؛ نوع الكودا: {ctype} (الثقة {conf}%)؛ السجل: {reg}؛ السياق الاجتماعي: {social}. {disclaimer}',
 'zh':'状态：{state}；元音样特征：{vowel}；运动：{dir}；尾音类型：{ctype}（置信度 {conf}%）；语域：{reg}；社交情境：{social}。{disclaimer}'}
DISC={'ru':'Вероятностная интерпретация по акустике; не доказанный перевод.','en':'Probabilistic acoustic interpretation; not a proven translation.','pt':'Interpretação acústica probabilística; não é uma tradução comprovada.','es':'Interpretación acústica probabilística; no es una traducción comprobada.','ar':'تفسير صوتي احتمالي؛ ليس ترجمة مثبتة.','zh':'基于声学的概率性解释，并非已证实的翻译。'}

def interpret(path, padded=None):
    aux=joblib.load(os.path.join(BASE,'ast_aux_probes.joblib'))
    emb=ast_embed(path)
    embc=cnn_embed(path)
    proba=_cnn_probe.predict_proba([embc])[0]; topi=int(np.argmax(proba)); ctype=_cnn_classes[topi]; conf=float(proba[topi])
    top3=[(_cnn_classes[int(i)],round(float(proba[int(i)]),3)) for i in np.argsort(-proba)[:3]]
    # state/depth/vowel/direction
    depth_est=float(10**aux['depth_reg'].predict([emb])[0])
    state='shallow' if depth_est<=10 else ('mid' if depth_est<=30 else 'deep')
    vi=float(aux['vowel_clf'].predict_proba([emb])[0][1])
    vowel='i' if vi>0.65 else ('a' if vi<0.35 else 'mixed')
    dp=aux['dir_clf'].predict_proba([emb])[0]; dcls=list(aux['dir_clf'].classes_); di=int(np.argmax(dp)); dkey={-1:'up',0:'level',1:'down'}[int(dcls[di])]
    dconf=float(dp[di])
    dur_est,dmode=estimate_duration(path,padded)
    dur_dir='down' if dur_est<0.5 else ('up' if dur_est>1.4 else 'level')
    # final direction: AST if confident, else duration rule
    direction = dkey if dconf>=0.60 else dur_dir
    peak_hz=spectral_peak(path)
    reg=REGISTER.get(ctype,'unknown'); social=SOCIAL.get(reg,'uncertain')
    features=dict(ctype=ctype,type_confidence=round(conf,3),type_top3=top3,depth_est_m=round(depth_est,1),state=state,
                  vowel=vowel,vowel_i_prob=round(vi,3),direction_ast=dkey,direction_ast_conf=round(dconf,3),
                  duration_est_s=round(dur_est,2),duration_mode=dmode,duration_rule_dir=dur_dir,
                  direction_final=direction,spectral_peak_hz=round(peak_hz,1),register=reg,social_context=social)
    out={'features':features,'languages':{}}
    for lang in ['ru','en','pt','es','ar','zh']:
        out['languages'][lang]=TPL[lang].format(
            state=STATE[state][lang],vowel=VOWEL[vowel][lang],dir=DIR[direction][lang],
            ctype=ctype,conf=int(round(conf*100)),reg=REG[reg][lang],social=SOC[social][lang],disclaimer=DISC[lang])
    return out

def main():
    ap=argparse.ArgumentParser(description='Whale coda acoustic translator')
    ap.add_argument('audio',help='WAV file')
    ap.add_argument('--padded',choices=['auto','yes','no'],default='auto')
    ap.add_argument('--json',action='store_true')
    ap.add_argument('--lang',default='all',help='all or comma list: ru,en,pt,es,ar,zh')
    a=ap.parse_args()
    padded={'auto':None,'yes':True,'no':False}[a.padded]
    r=interpret(a.audio,padded)
    if a.json: print(json.dumps(r,ensure_ascii=False,indent=2))
    else:
        print('FEATURES:',r['features'])
        langs=['ru','en','pt','es','ar','zh'] if a.lang=='all' else a.lang.split(',')
        for l in langs:
            print('\n['+l+']',r['languages'][l])
if __name__=='__main__': main()
