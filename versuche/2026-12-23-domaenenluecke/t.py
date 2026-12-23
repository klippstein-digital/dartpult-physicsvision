import sys,os,pickle,time,json
sys.path.insert(0,'/home/claude/physicsvision/src'); os.environ['PV_DATA']='/home/claude/pv_data'
import numpy as np, jax, jax.numpy as jnp, optax, net, data, cv2
P0=pickle.load(open('/home/claude/pv_data/hr.pkl','rb')); STEPS=500; SEED=int(sys.argv[1]) if len(sys.argv)>1 else 0
fwd=jax.jit(net.forward)
def ev(p):
    M=pickle.load(open('mess.pkl','rb')); out={}
    for k,L in M.items():
        n=f=fp=0; miss=[]
        for im,x0,y0,sc,tr in L:
            H=1/(1+np.exp(-np.asarray(fwd(p,jnp.asarray(im[None],jnp.float32)))[0,:,:,5]))
            pk=(H>.3)&(H==cv2.dilate(H,np.ones((7,7)))); v,u=np.nonzero(pk); Q=np.stack([u+x0,v+y0],1).astype(float)
            for uv,vis in tr:
                if vis: n+=1; f+=bool(len(Q)) and np.min(np.hypot(*(Q-uv).T))<3*sc
            for q in Q: fp+=min([np.hypot(*(q-uv)) for uv,_ in tr] or [1e9])>6*sc
        out[k]=dict(n=n,gefunden=round(f/n,4),fehlspitzen=round(fp/len(L),3))
    return out
def train(src):
    p=jax.tree.map(jnp.asarray,P0); opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(optax.warmup_cosine_decay_schedule(1e-4,1e-3,50,STEPS,2e-5))); st=opt.init(p)
    @jax.jit
    def step(p,st,x,c,H,V):
        (l,_),g=jax.value_and_grad(net.loss,has_aux=True)(p,x,c,H,V); u,st=opt.update(g,st); return optax.apply_updates(p,u),st,l
    r=np.random.default_rng(100+SEED); share=16//len(src)
    for i in range(STEPS):
        parts=[]
        for q,D in enumerate(src):
            m=share if q else 16-share*(len(src)-1); b=r.integers(0,len(D['im']),m); parts.append([D[k][b].copy() for k in ('im','cls','inst','tips','X')])
        x,c,ins,tips,X=(np.concatenate(z) for z in zip(*parts))
        if r.random()<.5: x,c,ins=x[:,:,::-1],c[:,:,::-1],ins[:,:,::-1]; tips[...,0]=np.where(tips[...,0]>-900,127-tips[...,0],tips[...,0]); X[...,0]=127-X[...,0]
        if r.random()<.5: x,c,ins=x[:,::-1],c[:,::-1],ins[:,::-1]; tips[...,1]=np.where(tips[...,0]>-900,127-tips[...,1],tips[...,1]); X[...,1]=127-X[...,1]
        H,V=data.targets(c,ins,tips,X,1.6); p,st,l=step(p,st,jnp.asarray(np.clip(x*r.uniform(.8,1.25,(16,1,1,1)),0,255),jnp.float32),jnp.asarray(c,jnp.int32),H,V)
    return p
z=np.load('/home/claude/pv_data/hr2.npz'); G={k:z[k][:4000] for k in z.files}; B,Z=(pickle.load(open(f+'.pkl','rb')) for f in ('breit','ziel'))
res={}; t=time.time()
arms={'A1':[G],'A2':[G,B],'A3':[G,Z],'A4':[G,B,Z]}
if SEED==0: res['A0']=ev(P0); print('A0',res['A0'],time.time()-t,flush=True)
for a,s in arms.items():
    p=train(s); pickle.dump(jax.tree.map(np.asarray,p),open(f'{a}_{SEED}.pkl','wb')); res[a]=ev(p); print(a,res[a],round(time.time()-t),flush=True)
    json.dump(res,open(f'erg_{SEED}.json','w'),indent=1)
