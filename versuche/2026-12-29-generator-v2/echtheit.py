"""Spitzen mit Echtheitsprüfung. Einstellung nur an Computerbildern."""
import sys; sys.path[:0]=['/home/claude/fotos1/skripte','/home/claude/fotos1/gen']
from messen import *; from spitzen import P
import methods as M, scene2 as S, os
def kand(p,im,x0,y0,scale):   # Kandidaten mit Merkmalen, Koordinaten im ganzen Bild
    h,w=im.shape[:2]; t=np.pad(im,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge'); o=np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]; m=M.Maps(o,x0,y0); out=[]
    for x,y,v,kr in M.peaks(m.vis,.15,max(2,2.0*scale)):
        ax=M.contact_axis(m,np.array([x,y]),scale); b=M.body(ax); q=np.array([x,y]); f=0.
        if ax is not None: q=q+ax['off']*np.array([-ax['a'][1],ax['a'][0]]); f=ax['front']
        # Laenge des Pfeils hinter der Spitze: Anteil Pfeilflaeche auf der Achse bis 60 mm
        l=0.
        if ax is not None: l=float((M.line_samples(1-m.seg[...,0]-m.seg[...,4],np.array([x,y])+ax['off']*np.array([-ax['a'][1],ax['a'][0]]),ax['a'],np.arange(3,45*scale,1.))>.5).mean())
        out.append([x+x0,y+y0,q[0]+x0,q[1]+y0,np.log(v/(1-v+1e-6)+1e-6)]+b+[f,l])
    return np.array(out).reshape(-1,12),o
def waehle(C,s,thr,scale):
    keep=[]
    for i in np.argsort(-s):
        if s[i]<thr: break
        if all(np.hypot(*(C[i,2:4]-C[j,2:4]))>5*scale for j in keep): keep.append(i)
    return keep
def einstellen(p,n0=75_000_000,n=300,fp=.3):
    X,Y,G,N=[],[],[],0
    for sd in range(n0,n0+n):
        sc,cam=S.make_scene(sd),S.cam_params(sd); x0,y0,w,h=S.board_crop(sc); im=S.shoot(sc,cam,x0,y0,w,h); mm=sc.f/np.linalg.norm(sc.O[:]); C,_=kand(p,im,x0,y0,mm); T=[t for t in S.truth(sc) if t['contact_visible']]; A=S.truth(sc); N+=len(T)
        D=np.stack([np.hypot(*(C[:,2:4]-t['uv']).T) for t in A],1)/mm if A and len(C) else np.full((len(C),1),99.)
        X.append(C); Y.append(D); G.append(mm)
    Z=np.concatenate(X)[:,4:]; y=np.concatenate([d.min(1)<2.5 for d in Y]).astype(float); mu,sd_=Z.mean(0),Z.std(0)+1e-6; F=np.c_[(Z-mu)/sd_,np.ones(len(Z))]
    w=np.zeros(F.shape[1])
    for _ in range(60): q=1/(1+np.exp(-F@w)); g=F.T@(q-y)+1e-2*w; H_=F.T@(F*(q*(1-q))[:,None])+1e-2*np.eye(len(w)); w-=np.linalg.solve(H_,g)
    sc_=lambda C:np.c_[(C[:,4:]-mu)/sd_,np.ones(len(C))]@w
    best=None
    for thr in np.linspace(6,-6,121):
        f=t=0
        for C,D,mm in zip(X,Y,G):
            if not len(C): continue
            k=waehle(C,sc_(C),thr,mm); f+=sum(D[i].min()>6 for i in k); t+=sum(any(D[i,j]<3 for i in k) for j in range(D.shape[1]) if D.shape[1]) if D.max()<9e9 and D[0,0]!=99. else 0
        if f/n<=fp: best=(thr,t,N,f/n)
        else: break
    print('Einstellung synthetisch: Schwelle %.1f, gefunden %d von %d, falsche je Bild %.2f'%best); return dict(mu=mu,sd=sd_,w=w,thr=best[0])
def fotos(p,E,bild=False):
    r={}
    for k in R:
        if k in('0026-01','0027-01'): continue
        im=cv2.imread(B+R[k]['file']); H1=lage(k); c=ab(H1,np.array([[-200,-200],[200,-200],[200,200],[-200,200]])); x0,y0=np.maximum(c.min(0).astype(int),0); x1,y1=c.max(0).astype(int); w=(min(x1,1080)-x0)//8*8; h=(min(y1,1920)-y0)//8*8
        mm=R[basis(k)]['conditions']['focalLengthPX']/R[basis(k)]['pose']['distanceMM']; C,_=kand(p,np.ascontiguousarray(im[y0:y0+h,x0:x0+w,::-1]),x0,y0,mm)
        s=np.c_[(C[:,4:]-E['mu'])/E['sd'],np.ones(len(C))]@E['w'] if len(C) else np.zeros(0); Q=ab(np.linalg.inv(H1),C[:,2:4]) if len(C) else np.zeros((0,2)); inn=np.hypot(*Q.T)<=172 if len(C) else np.zeros(0,bool)
        kk=[i for i in waehle(C,s,E['thr'],mm) if inn[i]]; t=ab(np.linalg.inv(H1),[P[k][:2]])[0] if k in P else None
        if t is not None and np.hypot(*t)>=175: t=None
        d=np.array([np.hypot(*(Q[i]-t)) for i in kk]) if t is not None and kk else np.array([])
        r[k]=dict(dart=t is not None,ab=float(d.min()) if len(d) else None,falsch=int((d>6).sum()) if t is not None else len(kk),bester=bool(len(d) and d[0]<3),feld=feld(*Q[kk[int(np.argmin(d))]]) if len(d) and d.min()<3 else None,wahr=feld(*t) if t is not None else None)
    return r
if __name__=='__main__':
    for pf in sys.argv[1:]:
        p=pickle.load(open(pf,'rb')); E=einstellen(p); pickle.dump(E,open(pf.replace('.pkl','_E.pkl'),'wb')); r=fotos(p,E); json.dump(r,open(pf.replace('.pkl','_fotos.json'),'w'),indent=0)
        for g,f in(('alle',lambda k:True),('Standort 1',lambda k:basis(k)=='0001-01'),('Standort 2',lambda k:basis(k)=='0030-01'),('Standort 3',lambda k:basis(k)=='0041-01')):
            q=[v for k,v in r.items() if f(k)]; d=[v for v in q if v['dart']]; ok=[v for v in d if v['ab'] is not None and v['ab']<3]
            print(os.path.basename(pf),g.ljust(10),f"gefunden {len(ok)}/{len(d)}  Feld richtig {sum(v['feld']==v['wahr'] for v in ok)}  falsche je Foto {sum(v['falsch'] for v in q)/len(q):.2f}  bester Vorschlag stimmt {sum(v['bester'] for v in d)}/{len(d)}  Abstand Median {np.median([v['ab'] for v in ok]) if ok else -1:.2f} mm",flush=True)
