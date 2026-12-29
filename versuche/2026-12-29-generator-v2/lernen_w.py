import sys,os; sys.path.insert(0,'/home/claude/fotos1/skripte'); os.environ['PV_DATA']='/home/claude/pv_data'
from messen import *; from spitzen import P
import data,optax,time
ARM=sys.argv[1]; STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 500; N=128
P0=pickle.load(open('/home/claude/fotos1/lauf/V3.pkl','rb')); r=np.random.default_rng(100); net.forward=net3.forward
G=pickle.load(open('/home/claude/fotos1/lauf/v2b.pkl','rb'))
train={'B1':[], 'Wa':[k for k in R if basis(k)!='0041-01'],'Wb':[k for k in R if basis(k)=='0041-01']}[ARM]
train=[k for k in train if k not in('0026-01','0027-01')]
E={}
for k in train:
    H1=lage(k); E[k]=(cv2.imread(B+R[k]['file'])[..., ::-1].copy(),np.array(P[k][:2]) if k in P else None,ab(H1,np.array([bp(i) for i in range(20)])),H1)
def farbe(x):   # x: B,128,128,3 (0..255)
    x=x.astype(np.float32)/255; n=len(x); u=lambda a,b,s=(n,1,1,1):r.uniform(a,b,s).astype(np.float32)
    x=x*np.exp(u(-.25,.25,(n,1,1,3))); x=np.clip(x,1e-3,None)**u(.75,1.35); g=x.mean(-1,keepdims=True); x=g+(x-g)*u(.7,1.5)
    m=x.mean((1,2),keepdims=True); x=(x-m)*u(.8,1.35)+m*u(.7,1.2)+u(-.06,.06); return np.clip(x*255,0,255)
def echt():
    k=train[r.integers(len(train))]; im,t,X,H1=E[k]; q=r.random()
    if t is not None and q<.7: c=t+r.uniform(-45,45,2)
    elif q<.85: c=X[r.integers(20)]+r.uniform(-40,40,2)
    else: a,ra=r.uniform(0,2*np.pi),190*np.sqrt(r.random()); c=ab(H1,[[ra*np.sin(a),ra*np.cos(a)]])[0]
    a,s=np.radians(r.uniform(-25,25)),r.uniform(.8,1.25); M=s*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); A=np.c_[M,np.array([63.5,63.5])-M@c]
    x=cv2.warpAffine(im,A,(N,N),flags=cv2.INTER_LINEAR if s>.9 else cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE)
    tips=np.full((4,3),-999,np.float32); 
    if t is not None: tips[0,:2],tips[0,2]=A[:,:2]@t+A[:,2],1
    return x,np.zeros((N,N),np.uint8),np.zeros((N,N),np.uint8),tips,(X@A[:,:2].T+A[:,2]).astype(np.float32)
def verlust(p,x,c,H,V,w):   # w=1 synthetisch (alles), 0 echt (nur Punkte)
    o=net.forward(p,x); lp=jax.nn.log_softmax(o[...,:5]); g=jnp.array([.4,3.,1.5,1.,.8])[c]; w_=w[:,None,None]
    seg=-jnp.mean(w_*g*jnp.take_along_axis(lp,c[...,None],-1)[...,0]); y=o[...,5:8]
    heat=jnp.mean((1+25*H)*(jnp.maximum(y,0)-y*H+jnp.log1p(jnp.exp(-jnp.abs(y)))))*4
    m=((c>=1)&(c<=3)).astype(jnp.float32)*w_; return seg+heat+jnp.sum(m*jnp.sum(jnp.abs(o[...,8:]-V),-1))/(jnp.sum(m)+1)*.3
p=jax.tree.map(jnp.asarray,P0); opt=optax.chain(optax.clip_by_global_norm(1.),optax.adam(optax.warmup_cosine_decay_schedule(5e-5,6e-4,50,STEPS,2e-5))); st=opt.init(p)
@jax.jit
def step(p,st,x,c,H,V,w):
    l,g=jax.value_and_grad(verlust)(p,x,c,H,V,w); u,st=opt.update(g,st); return optax.apply_updates(p,u),st,l
t0=time.time(); ne=8 if train else 0; ls=[]
for i in range(STEPS):
    parts=[]; ns=16-ne
    for D,m in((G,ns),): b=r.integers(0,len(D['im']),m); parts.append([D[k][b].copy() for k in('im','cls','inst','tips','X')])
    if ne: parts.append([np.stack(a) for a in zip(*[echt() for _ in range(ne)])])
    x,c,ins,tips,X=(np.concatenate(z) for z in zip(*parts))
    if r.random()<.5: x,c,ins=x[:,:,::-1],c[:,:,::-1],ins[:,:,::-1]; tips[...,0]=np.where(tips[...,0]>-900,127-tips[...,0],-999); X[...,0]=127-X[...,0]
    if r.random()<.5: x,c,ins=x[:,::-1],c[:,::-1],ins[:,::-1]; tips[...,1]=np.where(tips[...,0]>-900,127-tips[...,1],-999); X[...,1]=127-X[...,1]
    H_,V=data.targets(c,ins,tips,X,1.6); w=np.r_[np.ones(ns),np.zeros(ne)].astype(np.float32)
    p,st,l=step(p,st,jnp.asarray(np.where(w[:,None,None,None]>0,np.clip(x*r.uniform(.85,1.18,(16,1,1,3)),0,255),farbe(x)),jnp.float32),jnp.asarray(c,jnp.int32),H_,V,w); ls.append(float(l))
    if i%50==49: print(ARM,i+1,round(np.mean(ls[-50:]),3),round(time.time()-t0),flush=True); pickle.dump(jax.tree.map(np.asarray,p),open(f'/home/claude/fotos1/lauf/{ARM}.pkl','wb'))
