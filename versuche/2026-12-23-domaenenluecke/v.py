import sys,os,pickle,time
sys.path.insert(0,'/home/claude/physicsvision/src'); os.environ['PV_DATA']='/home/claude/pv_data'
import numpy as np, cv2
import scene as S, data
from multiprocessing import Pool
N=128
def mk(seed,dom):
    if dom!='breit': return S.make_scene(seed,dom),S.cam_params(seed,dom)
    r=np.random.default_rng(seed^0xABCDE)
    sc=S.make_scene(seed,'brett' if r.random()<.5 else 'grund')
    sc.tex,sc.hole,sc.fade=r.uniform(.05,.4),r.uniform(0,.4),r.uniform(0,1)
    return sc,dict(blur=r.uniform(.5,2.4),noise=r.uniform(1.5,16),wb=r.uniform(.78,1.22,3),exp=r.uniform(.4,1.25),seed=int(r.integers(2**31)))
def patches(a):
    seed,dom,k=a; r=np.random.default_rng(seed+77); sc,cam=mk(seed,dom); tr,X=S.truth(sc),data.cross_points(sc); out=[]
    for _ in range(k):
        q=r.random()
        if q<.65 and tr: t=tr[r.integers(len(tr))]['uv']+r.uniform(-45,45,2)
        elif q<.8: t=X[r.integers(20)]+r.uniform(-40,40,2)
        else:
            an,ra=r.uniform(0,2*np.pi),190*np.sqrt(r.random()); t=S.project(sc,[[ra*np.sin(an),ra*np.cos(an),0]])[0]
        x0,y0=int(np.clip(t[0]-64,0,S.W-N)),int(np.clip(t[1]-64,0,S.H-N))
        im=S.shoot(sc,cam,x0,y0,N,N); c,i=S.labels(sc,x0,y0,1,1,N,N)
        tips=np.full((4,3),-999,np.float32)
        for j,d in enumerate(tr): tips[j,:2],tips[j,2]=d['uv']-[x0,y0],d['contact_visible']
        out.append((im,c,i,tips,(X-[x0,y0]).astype(np.float32)))
    return out
def build(jobs):
    with Pool(2) as p: o=[x for l in p.imap(patches,jobs,chunksize=8) for x in l]
    return {k:np.stack([a[n] for a in o]) for n,k in enumerate(('im','cls','inst','tips','X'))}
def full(a):
    seed,dom=a; sc,cam=mk(seed,dom); x0,y0,w,h=S.board_crop(sc); w,h=w//96*96+96,h//96*96+96
    im=S.shoot(sc,cam,x0,y0,w,h); D=np.linalg.norm(sc.O[:]); return im,x0,y0,sc.f/D,[(t['uv'],t['contact_visible']) for t in S.truth(sc)]
if __name__=='__main__':
    t=time.time()
    pickle.dump(build([(41_000_000+i,'breit',4) for i in range(750)]),open('breit.pkl','wb')); print('breit',time.time()-t,flush=True)
    pickle.dump(build([(42_000_000+i,'licht',16) for i in range(25)]+[(43_000_000+i,'brett',16) for i in range(25)]),open('ziel.pkl','wb')); print('ziel',time.time()-t,flush=True)
    with Pool(2) as p: pickle.dump({k:p.map(full,[(s+i,d) for i in range(100)],chunksize=5) for k,s,d in (('test',300_000,'grund'),('v_licht',500_000,'licht'),('v_brett',400_000,'brett'))},open('mess.pkl','wb'))
    print('mess',time.time()-t,flush=True)
