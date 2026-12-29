import sys,pickle; sys.path.insert(0,'/home/claude/fotos1/skripte'); sys.path.insert(0,'/home/claude/dartpult-physicsvision/src')
from messen import *; import scene as S, data
from spitzen import P
p=pickle.load(open(NETZE['Studie'],'rb'))
def netzlauf(im):
    h,w=im.shape[:2]; t=np.pad(im,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge'); return np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]
g=n=0; KR=[]
for sd in range(300_000,300_030):
    sc,cam=S.make_scene(sd,'grund'),S.cam_params(sd,'grund'); x0,y0,w,h=S.board_crop(sc); im=S.shoot(sc,cam,x0,y0,w,h); o=netzlauf(im); V=sig(o[...,5:8]); q,s=kopf(V,0); mm=sc.f/np.linalg.norm(sc.O[:])
    for t in S.truth(sc):
        if t['contact_visible']:
            d=np.hypot(*(q+[x0,y0]-t['uv']).T); n+=1; g+=bool((s[d<3*mm]>.3).any())
    X=data.cross_points(sc); c,cs=kopf(V,2)
    for u in X: d=np.hypot(*(c+[x0,y0]-u).T); KR.append(bool((cs[d<4*mm]>.3).any()))
print('synthetisch gefunden',g,'von',n,'| Drahtkreuze',np.mean(KR))
# Nebeneinander: synthetisch und echt, jeweils mit Klassenkarte
F=np.array([[0,0,0],[255,255,0],[255,0,0],[0,255,0],[120,120,120]],np.uint8)
def zeig(im,o,m):
    k=F[o[...,:5].argmax(-1)]; a=np.hstack([im,cv2.addWeighted(im,.35,k,.65,0),(np.stack([sig(o[...,5]),sig(o[...,6]),sig(o[...,7])],-1)*255).astype(np.uint8)]); return a[m[1]:m[1]+300,:]
sc,cam=S.make_scene(300_003,'grund'),S.cam_params(300_003,'grund'); x0,y0,w,h=S.board_crop(sc); im=S.shoot(sc,cam,x0,y0,w,h); o=netzlauf(im)
a=np.hstack([im,cv2.addWeighted(im,.35,F[o[...,:5].argmax(-1)],.65,0),(sig(o[...,5:8])*255).astype(np.uint8)])
k='0021-01'; e=cv2.imread(B+R[k]['file'])[..., ::-1]; H1=lage(k); c=ab(H1,np.array([[-190,-190],[190,190]])); u0,v0=np.maximum(c.min(0).astype(int),0); u1,v1=c.max(0).astype(int); e=np.ascontiguousarray(e[v0:v1,u0:u1]); oe=netzlauf(e)
b=np.hstack([e,cv2.addWeighted(e,.35,F[oe[...,:5].argmax(-1)],.65,0),(sig(oe[...,5:8])*255).astype(np.uint8)])
W=max(a.shape[1],b.shape[1]); f=lambda z:cv2.copyMakeBorder(np.ascontiguousarray(z),0,10,0,W-z.shape[1],cv2.BORDER_CONSTANT)
cv2.imwrite('/tmp/neben.png',np.vstack([f(a),f(b)])[..., ::-1])
