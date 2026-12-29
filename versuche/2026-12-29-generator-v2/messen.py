import sys,pickle,json; sys.path.insert(0,'/home/claude/fotos1/skripte'); sys.path.insert(0,'/home/claude/dartpult-physicsvision/src')
from brett import *; from spitzen import P,WAHR
import jax,jax.numpy as jnp,net
sys.path.insert(0,'/home/claude/fotos1/gen'); import net3
RP='/home/claude/dartpult-physicsvision/'
NETZE={'Studie':RP+'netze/hr.pkl','Streuung 1':RP+'versuche/2026-12-23-domaenenluecke/netze/A2_0.pkl','Streuung 2':RP+'versuche/2026-12-23-domaenenluecke/netze/A2_1.pkl'}
L=json.load(open('/home/claude/fotos1/lage.json'))
def lage(k):   # Handpunkte des Standorts, dazu nur die Verschiebung gegen dessen erstes Foto
    b=basis(k); return np.array(L[k])@np.linalg.inv(np.array(L[b]))@H(b)
_f1,_f3=jax.jit(net.forward),jax.jit(net3.forward)
def fwd(p,x): return (_f3 if len(p)>15 else _f1)(p,x)
sig=lambda x:1/(1+np.exp(-x))
def kopf(H_,ch,thr=.02):
    h=H_[...,ch]; pk=(h>thr)&(h==cv2.dilate(h,np.ones((7,7)))); v,u=np.nonzero(pk); return np.stack([u,v],1).astype(float),h[v,u]
if __name__=='__main__':
    D={}
    for ord_ in ('RGB','BGR'):
        for n,p in NETZE.items():
            p=pickle.load(open(p,'rb'))
            for k in R:
                if ord_=='BGR' and n!='Studie': continue
                im=cv2.imread(B+R[k]['file']); H1=lage(k); c=ab(H1,np.array([[-200,-200],[200,-200],[200,200],[-200,200]]))
                x0,y0=np.maximum(c.min(0).astype(int),0); x1,y1=c.max(0).astype(int); w=(min(x1,1080)-x0)//8*8; h=(min(y1,1920)-y0)//8*8
                t=im[y0:y0+h,x0:x0+w]; t=np.pad(t,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge')
                if ord_=='RGB': t=t[...,::-1]
                o=np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]; S=sig(o[...,5:8])
                D[ord_,n,k]=dict(H=H1,vis=kopf(S,0),tip=kopf(S,1),kreuz=kopf(S,2),off=(x0,y0))
    pickle.dump(D,open('/home/claude/fotos1/netz.pkl','wb')); print(len(D))
