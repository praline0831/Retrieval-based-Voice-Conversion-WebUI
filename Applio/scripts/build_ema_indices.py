import numpy as np, faiss, os
from pathlib import Path
ROOT=Path('/data0/xbs66/class_project/SVC/RVC')
EMA=ROOT/'logs/ema'; WORK=ROOT/'Applio/work/ema_ablation'; FEAT=WORK/'features'; IDX=WORK/'indexes'; IDX.mkdir(parents=True,exist_ok=True)
# 用 EMA filelist 中有效真实切片（去掉 mute 重复行与 log 路径中的 608_2 不存在）
rows=[l.strip().split('|') for l in (EMA/'filelist.txt').read_text(encoding='utf-8').splitlines() if l.strip()]
stems=[]
seen=set()
for r in rows:
    wav=r[0]
    if 'logs/mute' in wav: continue
    stem=Path(wav).stem
    if stem in seen: continue
    seen.add(stem); stems.append(stem)
print('real slices', len(stems))
def load_dir(d, pick=None):
    fs=[Path(d)/f'{s}.npy' for s in (pick or stems)]
    return np.concatenate([np.load(str(p)).astype(np.float32) for p in fs],axis=0)
cv=load_dir(EMA/'3_feature768'); zh=load_dir(FEAT/'zh768'); jp=load_dir(FEAT/'jp768'); jpzh=load_dir(FEAT/'jpzh1536')
mix=np.concatenate([zh,jp],axis=0)
for name,mat in [('ema_repro_cv',cv),('ema_repro_zh',zh),('ema_repro_jp',jp),('ema_repro_jpzh',jpzh),('ema_repro_dualview_mix',mix)]:
    idx=faiss.IndexFlatL2(mat.shape[1]); idx.add(mat); out=IDX/(name+'.index'); faiss.write_index(idx,str(out))
    print(name, mat.shape, '->', out)
