from pathlib import Path
import json
import numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'步骤一二'
TMP=Path(__file__).resolve().parent
def load(name,codec=None):
    p=SRC/'picture'/f'{name}.png' if codec is None else SRC/'out/reconstructed'/codec/'bpp_0.25'/f'{name}.png'
    rgb=np.asarray(Image.open(p).convert('RGB'),dtype=float)
    return rgb@np.array([.299,.587,.114])

edges=[]; blocks=[]
for name in [f'kodim{i:02d}' for i in range(1,25)]:
    orig=load(name);j=load(name,'jpeg');s=load(name,'spiht')
    for orientation in ['horizontal','vertical']:
        ref=orig if orientation=='horizontal' else orig.T
        jj=j if orientation=='horizontal' else j.T
        ss=s if orientation=='horizontal' else s.T
        windows=sliding_window_view(ref,25,axis=1)
        left=windows[...,:8];right=windows[...,-8:]
        std=np.maximum(left.std(axis=-1),right.std(axis=-1))
        contrast=right.mean(axis=-1)-left.mean(axis=-1)
        grad=abs(windows[...,13]-windows[...,12])
        valid=(std<3)&(abs(contrast)>55)&(grad>25)
        yy,xx=np.where(valid)
        # Keep edges with flat reference flanks; rank visible flank oscillations.
        candidates=[]
        for y,x in zip(yy[::3],xx[::3]):
            a=ref[y,x:x+25];b=ss[y,x:x+25]
            amp=0;side=''
            for lo,hi in [(0,9),(17,25)]:
                rr=b[lo:hi];oo=a[lo:hi]
                d=np.diff(rr)
                swing=np.ptp(rr)-np.ptp(oo)
                turn=np.any((d[:-1]*d[1:]<0)&(np.minimum(abs(d[:-1]),abs(d[1:]))>1))
                if turn and swing>amp:amp=float(swing);side=f'{lo}:{hi}'
            if amp>5:
                candidates.append(dict(image=name,orientation=orientation,fixed=int(y),start=int(x),end=int(x+25),score=amp,contrast=float(contrast[y,x]),std=float(std[y,x]),side=side))
        edges.extend(sorted(candidates,key=lambda x:-x['score'])[:4])
        if name in ['kodim03','kodim10','kodim16','kodim23','kodim20']:
            for y in range(10,ref.shape[0]-10,4):
                for start in range(16,ref.shape[1]-80,8):
                    a=ref[y,start:start+64];b=jj[y,start:start+64]
                    if np.std(a)>10 or np.max(abs(np.diff(a)))>5:continue
                    boundaries=np.arange(8,64,8)
                    jumps=abs(np.diff(b))[boundaries-1]
                    excess=jumps-abs(np.diff(a))[boundaries-1]
                    score=float(np.sort(excess)[-3:].sum())
                    if score>15:blocks.append(dict(image=name,orientation=orientation,fixed=y,start=start,end=start+64,score=score,ref_std=float(np.std(a))))
edges=sorted(edges,key=lambda x:-x['score']);blocks=sorted(blocks,key=lambda x:-x['score'])
def diverse(rows,n):
    out=[];seen=set()
    for r in rows:
        if r['image'] in seen:continue
        out.append(r);seen.add(r['image'])
        if len(out)>=n:break
    return out
selected=diverse(edges,8)+diverse(blocks,4)
(TMP/'profile_candidates.json').write_text(json.dumps({'edges':edges[:30],'blocks':blocks[:20]},indent=2),encoding='utf-8')
fig,axes=plt.subplots(len(selected),2,figsize=(12,3*len(selected)))
for axs,r in zip(axes,selected):
    orig=load(r['image']);j=load(r['image'],'jpeg');s=load(r['image'],'spiht')
    f,st,en=r['fixed'],r['start'],r['end'];hor=r['orientation']=='horizontal'
    vals=[a[f,st:en] if hor else a[st:en,f] for a in [orig,j,s]]
    for a,label in zip(vals,['original','jpeg','spiht']):axs[1].plot(range(st,en),a,label=label)
    axs[1].legend();axs[1].set_title(str(r))
    if hor:
        axs[0].imshow(orig[max(0,f-35):f+36,max(0,st-15):en+15],cmap='gray',vmin=0,vmax=255,extent=[max(0,st-15),en+15,f+36,max(0,f-35)])
        axs[0].plot([st,en-1],[f,f],c='red')
    else:
        axs[0].imshow(orig[max(0,st-15):en+15,max(0,f-35):f+36],cmap='gray',vmin=0,vmax=255,extent=[max(0,f-35),f+36,en+15,max(0,st-15)])
        axs[0].plot([f,f],[st,en-1],c='red')
fig.tight_layout();fig.savefig(TMP/'profile_candidates.png',dpi=110)
print(json.dumps(selected,indent=2))
