import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
from messen import *; from spitzen import P
import os
import scene as S
W20=np.array([bp(i) for i in range(20)]); O='/home/claude/fotos1/lauf/'
arme={'A0 Studie':NETZE['Studie'],'B0 Streuung':NETZE['Streuung 1'],'B0f Farbe angeglichen':NETZE['Streuung 1'],'B1 nur synthetisch, bunt':O+'B1.pkl','B2a mit Fotos 1+2':O+'B2a.pkl','B2b mit Fotos 3':O+'B2b.pkl','C2a laenger, Fotos 1+2':O+'C2a.pkl','C2b laenger, Fotos 3':O+'C2b.pkl'}
# Farbmittel synthetischer Bretter
q=[]
for sd in range(300_100,300_112):
    sc,cam=S.make_scene(sd,'grund'),S.cam_params(sd,'grund'); x0,y0,w,h=S.board_crop(sc); q.append(S.shoot(sc,cam,x0+w//4,y0+h//4,w//2,h//2).reshape(-1,3).astype(float))
q=np.concatenate(q); SM,SS=q.mean(0),q.std(0)
def lauf(p,k,ang):
    im=cv2.imread(B+R[k]['file']); H1=lage(k); c=ab(H1,np.array([[-200,-200],[200,-200],[200,200],[-200,200]])); x0,y0=np.maximum(c.min(0).astype(int),0); x1,y1=c.max(0).astype(int); w=(min(x1,1080)-x0)//8*8; h=(min(y1,1920)-y0)//8*8
    t=im[y0:y0+h,x0:x0+w,::-1].astype(np.float32)
    if ang: m=t[h//4:3*h//4,w//4:3*w//4].reshape(-1,3); t=np.clip((t-m.mean(0))/m.std(0)*SS+SM,0,255)
    t=np.pad(t,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge'); o=np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]; s=sig(o[...,5:8])
    f=lambda a:(ab(np.linalg.inv(H1),a[0]+[x0,y0]) if len(a[0]) else np.zeros((0,2)),a[1]); return f(kopf(s,0)),f(kopf(s,2))
ks=[k for k in R if k not in('0026-01','0027-01')]; gr={'Standort 1+2':[k for k in ks if basis(k)!='0041-01'],'Standort 3':[k for k in ks if basis(k)=='0041-01']}
AUS={}
for n,pf in arme.items():
    if not os.path.exists(pf): continue
    p=pickle.load(open(pf,'rb'))
    for g,kk in gr.items():
        ge=[];top=[];fe=[];med=[];kr=[];ke=[];kf=0;einz={}
        for k in kk:
            (q,s),(c,cs)=lauf(p,k,'angeglichen' in n); inn=np.hypot(*q.T)<=172 if len(q) else np.zeros(0,bool); t=ab(np.linalg.inv(lage(k)),[P[k][:2]])[0] if k in P else None
            if t is not None and np.hypot(*t)<175:
                d=np.hypot(*(q-t).T) if len(q) else np.zeros(0); b=(d<3)&(s>.3); ge.append(b.any()); fe.append(((d>6)&inn&(s>.3)).sum())
                j=np.argmax(np.where(inn,s,0)) if inn.any() else None; top.append(j is not None and s[j]>.1 and d[j]<3); einz[k]=(bool(b.any()),bool(top[-1]))
                if b.any(): med.append(d[b][np.argmax(s[b])])
            else: fe.append((inn&(s>.3)).sum())
            for w in W20:
                d=np.hypot(*(c-w).T) if len(c) else np.array([99.]); b=(d<4)&((cs if len(c) else np.zeros(1))>.3); kr.append(b.any())
                if b.any(): ke.append(d[b].min())
            if len(c): kf+=((np.min(np.hypot(c[:,None,0]-W20[None,:,0],c[:,None,1]-W20[None,:,1]),1)>8)&(cs>.3)).sum()
        AUS[n,g]=dict(gefunden=int(sum(ge)),n=len(ge),staerkste=int(sum(top)),fehl=float(np.mean(fe)),median=float(np.median(med)) if med else None,kreuze=float(np.mean(kr)),kreuz_mm=float(np.median(ke)) if ke else None,kreuz_falsch=kf/len(kk),einzeln=einz)
        a=AUS[n,g]; print(f"{n:26s} {g:13s} gefunden {a['gefunden']:2d}/{a['n']}  staerkste stimmt {a['staerkste']:2d}/{a['n']}  Fehlspitzen/Foto {a['fehl']:.2f}  Abstand {a['median'] if a['median'] is None else round(a['median'],2)} mm | Kreuze {a['kreuze']*100:.0f}% {a['kreuz_mm'] if a['kreuz_mm'] is None else round(a['kreuz_mm'],2)} mm falsch {a['kreuz_falsch']:.1f}",flush=True)
json.dump({' | '.join(k):v for k,v in AUS.items()},open('/home/claude/fotos1/ergebnis.json','w'),indent=1,ensure_ascii=False)
