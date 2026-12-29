"""Trainingsausschnitte aus der zweiten Fassung des Generators."""
import sys,pickle,time; sys.path.insert(0,'/home/claude/fotos1/gen')
import numpy as np, scene2 as S
from multiprocessing import Pool
N=128
def kreuze(sc):
    a=(np.arange(20)+.5)*np.pi/10+np.array(sc.dth[:]); r=170+sc.dr[5]; return S.project(sc,np.stack([r*np.sin(a),r*np.cos(a),np.full(20,sc.wire_h)],1))
def patches(a):
    seed,k=a; r=np.random.default_rng(seed+77); sc,cam=S.make_scene(seed),S.cam_params(seed); tr,X=S.truth(sc),kreuze(sc); out=[]
    for _ in range(k):
        q=r.random()
        if q<.60 and tr: t=tr[r.integers(len(tr))]['uv']+r.uniform(-45,45,2)
        elif q<.72 and tr:   # Pfeilkoerper: Flight und Shaft als Verwechslungsgefahr
            d=sc.d[int(r.integers(sc.nd))]; L=d.sp+d.Lb+d.Ls+d.Lf; t=S.project(sc,np.array(d.C[:])+r.uniform(.3,1)*L*np.array(d.a[:]))[0]+r.uniform(-25,25,2)
        elif q<.84: t=X[r.integers(20)]+r.uniform(-40,40,2)
        else: an,ra=r.uniform(0,2*np.pi),205*np.sqrt(r.random()); t=S.project(sc,[[ra*np.sin(an),ra*np.cos(an),0]])[0]
        x0,y0=int(np.clip(t[0]-64,0,S.W-N)),int(np.clip(t[1]-64,0,S.H-N)); im=S.shoot(sc,cam,x0,y0,N,N); c,i=S.labels(sc,x0,y0,1,1,N,N)
        tips=np.full((4,3),-999,np.float32)
        for j,d in enumerate(tr): tips[j,:2],tips[j,2]=d['uv']-[x0,y0],d['contact_visible']
        out.append((im,c,i,tips,(X-[x0,y0]).astype(np.float32)))
    return out
if __name__=='__main__':
    start,n,ziel=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; t=time.time()
    with Pool(2) as p: o=[x for l in p.imap(patches,[(start+i,4) for i in range(n)],chunksize=8) for x in l]
    pickle.dump({k:np.stack([a[j] for a in o]) for j,k in enumerate(('im','cls','inst','tips','X'))},open(ziel,'wb')); print(len(o),round(time.time()-t),'s')
