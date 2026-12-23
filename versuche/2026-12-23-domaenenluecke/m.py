import pickle,sys,os,json
sys.path.insert(0,'/home/claude/physicsvision/src'); os.environ['PV_DATA']='/home/claude/pv_data'
import numpy as np,jax,jax.numpy as jnp,net,cv2
fwd=jax.jit(net.forward); M=pickle.load(open('mess.pkl','rb')); S=sys.argv[1]
def run(p,L):
    F,T=[],[]   # Fehlspitzen-Werte; bester Wert je sichtbarem Kontakt
    for im,x0,y0,sc,tr in L:
        H=1/(1+np.exp(-np.asarray(fwd(p,jnp.asarray(im[None],jnp.float32)))[0,:,:,5])); pk=(H>.02)&(H==cv2.dilate(H,np.ones((7,7)))); v,u=np.nonzero(pk); Q=np.stack([u+x0,v+y0],1).astype(float); s=H[v,u]
        d=np.stack([np.hypot(*(Q-uv).T) for uv,_ in tr]) if tr else np.zeros((0,len(Q)))
        for j,(uv,vis) in enumerate(tr):
            if vis: k=d[j]<3*sc; T.append(s[k].max() if k.any() else 0)
        F+=list(s[(d.min(0)>6*sc)] if len(tr) else s)
    return np.array(F),np.array(T),len(L)
for a in ('A0','A1','A2','A3','A4'):
    p=pickle.load(open('/home/claude/pv_data/hr.pkl' if a=='A0' else f'{a}_{S}.pkl','rb')); o=[]
    for k,L in M.items():
        F,T,n=run(p,L); F=np.sort(F)[::-1]; r=[]
        for q in (0.5,1,5):
            m=int(q*n); t=F[m] if m<len(F) else .02; r.append(round(100*np.mean(T>t),1))
        o.append((k,r))
    print(a,o,flush=True)
