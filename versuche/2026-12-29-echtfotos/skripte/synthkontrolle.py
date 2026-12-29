import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
from messen import *; import scene as S
for n in('B2a','C2a','C2b'):
    p=pickle.load(open(f'/home/claude/fotos1/lauf/{n}.pkl','rb')); g=m=f=0
    for sd in range(300_000,300_030):
        sc,cam=S.make_scene(sd,'grund'),S.cam_params(sd,'grund'); x0,y0,w,h=S.board_crop(sc); im=S.shoot(sc,cam,x0,y0,w,h); t=np.pad(im,((0,(-h)%96),(0,(-w)%96),(0,0)),mode='edge'); o=np.asarray(fwd(p,jnp.asarray(t[None],jnp.float32)))[0][:h,:w]; q,s=kopf(sig(o[...,5:8]),0); q=q+[x0,y0]; mm=sc.f/np.linalg.norm(sc.O[:]); T=S.truth(sc); D=np.stack([np.hypot(*(q-t['uv']).T) for t in T]) if T else np.full((1,len(q)),99.)
        f+=((D.min(0)>6*mm)&(s>.3)).sum()
        for j,t in enumerate(T):
            if t['contact_visible']: m+=1; g+=bool((s[D[j]<3*mm]>.3).any())
    print(n,'synthetisch',g,'/',m,'Fehlspitzen/Bild',round(f/30,1))
