import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
import stuecke,scene2 as S,numpy as np,cv2
from brett import *; from spitzen import P
np.set_printoptions(precision=0,suppress=True)
F=[]
for sd in range(71_000_000,71_000_600):
    sc,cam=S.make_scene(sd),S.cam_params(sd); L=np.array(sc.lcol[:])*(sc.dif+sc.dif2)*.75+np.array(sc.acol[:])*sc.amb; r=np.random.default_rng(1); c2=dict(cam,noise=0,scharf=0); F.append(S.entwickle(np.float32([[np.array(c[:])*L for c in sc.col]]),c2,r)[0])
F=np.array(F).astype(float)
E={'Lampe':[(55,28,9),(243,178,108),(229,29,32),(91,149,47)],'47 Grad':[(48,26,12),(239,177,114),(204,37,35),(80,126,42)],'Tageslicht':[(17,5,3),(164,114,88),(138,19,31),(48,76,31)]}
for j,n in enumerate(('schwarz','creme','rot','gruen')):
    print(n.ljust(8),'Generator 5/50/95 %:',np.percentile(F[:,j],[5,50,95],0).tolist())
    for k,e in E.items(): print('   ',k,e[j],'Rang im Generator',[(F[:,j,q]<e[j][q]).mean().round(2) for q in range(3)])
# naechster Nachbar ueber alle vier Farben zusammen
for k,e in E.items(): d=np.abs(F-np.array(e)).mean((1,2)); print(k,'mittlerer Farbabstand der 10 naechsten von 600 Szenen',np.sort(d)[:10].mean().round(1))
z=[]
for sd in range(72_000_000,72_000_040):
    for im,c,i,tips,X in stuecke.patches((sd,1)):
        if ((tips[:,0]>10)&(tips[:,0]<118)&(tips[:,1]>10)&(tips[:,1]<118)).any(): z.append(im)
    if len(z)>=16: break
e=[]
for k in ('0002-01','0007-01','0008-01','0012-01','0018-01','0021-01','0035-01','0039-01','0013-01','0033-01','0042-01','0044-01','0047-01','0050-01','0052-01','0055-01'):
    im=cv2.imread(B+R[k]['file'])[...,::-1]; x,y=[int(v) for v in P[k][:2]]; e.append(im[y-64:y+64,x-84:x+44])
f=lambda l:np.vstack([np.hstack([cv2.resize(a,(256,256),interpolation=cv2.INTER_CUBIC) for a in l[i:i+8]]) for i in(0,8)])
cv2.imwrite('/tmp/stk.png',np.vstack([f(e),np.full((16,2048,3),255,np.uint8),f(z[:16])])[...,::-1])
