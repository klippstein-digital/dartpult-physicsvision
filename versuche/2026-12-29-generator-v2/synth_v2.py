import sys; sys.path[:0]=['/home/claude/fotos1/skripte','/home/claude/fotos1/gen']
from messen import fwd,sig,kopf,jnp,np,pickle; import scene2 as S
p=pickle.load(open(sys.argv[1],'rb')); g=m=f=0; n=100
for sd in range(74_000_000,74_000_000+n):
    sc,cam=S.make_scene(sd),S.cam_params(sd); x0,y0,w,h=S.board_crop(sc); im=S.shoot(sc,cam,x0,y0,w,h); t=np.pad(im,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge'); o=np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]; q,s=kopf(sig(o[...,5:8]),0); q=q+[x0,y0]; mm=sc.f/np.linalg.norm(sc.O[:]); T=S.truth(sc); D=np.stack([np.hypot(*(q-t['uv']).T) for t in T]) if T else np.full((1,len(q)),999.)
    f+=((D.min(0)>6*mm)&(s>.3)).sum()
    for j,t in enumerate(T):
        if t['contact_visible']: m+=1; g+=bool((s[D[j]<3*mm]>.3).any())
print('synthetisch V2:',g,'von',m,'Fehlspitzen je Bild',round(f/n,2))
