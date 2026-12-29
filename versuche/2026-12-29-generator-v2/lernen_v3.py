import sys,os,pickle,time; sys.path[:0]=['/home/claude/fotos1/gen','/home/claude/dartpult-physicsvision/src']; os.environ['PV_DATA']='/home/claude/pv_data'
import numpy as np,net3,jax,jax.numpy as jnp,optax,net,data
D=[pickle.load(open('/home/claude/fotos1/lauf/'+f,'rb')) for f in('v2.pkl','v2b.pkl')]; D={k:np.concatenate([d.pop(k) for d in D]) for k in('im','cls','inst','tips','X')}; START,NAME,STEPS,LR=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4])
net.forward=net3.forward; p=jax.tree.map(jnp.asarray,net3.erweitern(pickle.load(open(START,'rb')))); opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(optax.warmup_cosine_decay_schedule(1e-4,LR,100,STEPS,2e-5))); st=opt.init(p); r=np.random.default_rng(7)
@jax.jit
def step(p,st,x,c,H,V):
    (l,a),g=jax.value_and_grad(net.loss,has_aux=True)(p,x,c,H,V); u,st=opt.update(g,st); return optax.apply_updates(p,u),st,l,a[1]
t=time.time(); L=[]
for i in range(STEPS):
    b=r.integers(0,len(D['im']),16); x,c,ins,tips,X=(D[k][b].copy() for k in('im','cls','inst','tips','X'))
    if r.random()<.5: x,c,ins=x[:,:,::-1],c[:,:,::-1],ins[:,:,::-1]; tips[...,0]=np.where(tips[...,0]>-900,127-tips[...,0],-999); X[...,0]=127-X[...,0]
    if r.random()<.5: x,c,ins=x[:,::-1],c[:,::-1],ins[:,::-1]; tips[...,1]=np.where(tips[...,0]>-900,127-tips[...,1],-999); X[...,1]=127-X[...,1]
    if r.random()<.5: x,c,ins=x.transpose(0,2,1,3),c.transpose(0,2,1),ins.transpose(0,2,1); tips[...,:2]=tips[...,1::-1].copy(); X=X[...,::-1].copy()
    H,V=data.targets(c,ins,tips,X,1.6); x=np.clip(x*r.uniform(.85,1.18,(16,1,1,3)),0,255); p,st,l,h=step(p,st,jnp.asarray(x,jnp.float32),jnp.asarray(c,jnp.int32),H,V); L.append((float(l),float(h)))
    if i%250==249: print(i+1,np.round(np.mean(L[-250:],0),3),round(time.time()-t),flush=True); pickle.dump(jax.tree.map(np.asarray,p),open(f'/home/claude/fotos1/lauf/{NAME}.pkl','wb'))
print('FERTIG',flush=True)
