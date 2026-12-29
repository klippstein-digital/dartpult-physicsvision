import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
from messen import lage; from brett import *; from PIL import Image
np.set_printoptions(precision=0,suppress=True)
rng=np.random.default_rng(0); r=np.sqrt(rng.uniform(0,170**2,30000)); a=rng.uniform(0,2*np.pi,30000); X,Y=r*np.sin(a),-r*np.cos(a)
g=(np.degrees(a)+9)%18; draht=np.minimum(r*np.radians(np.minimum(g,18-g)),np.min(np.abs(r[:,None]-np.array([6.35,15.9,99,107,162,170])),1)); i=(((np.degrees(a)+9)%360)//18).astype(int)%20
ring=((r>99)&(r<107))|((r>162)&(r<170)); inn=r<15.9
K={'schwarz':(i%2==0)&~ring&~inn,'creme':(i%2==1)&~ring&~inn,'rot':(i%2==0)&ring,'gruen':(i%2==1)&ring}
for k in('0001-01','0021-01','0030-01','0041-01','0052-01','0054-01','0027-01'):
    im=cv2.imread(B+R[k]['file'])[...,::-1]; q=ab(lage(k),np.c_[X,Y]); v=cv2.remap(im,q[:,:1].astype(np.float32),q[:,1:].astype(np.float32),cv2.INTER_NEAREST)[:,0].astype(float)
    print(k,'Guete',Image.open(B+R[k]['file']).quantization[0][:4],end=' ')
    for n,m in K.items(): s=v[m&(draht>2)]; print(n,np.median(s,0),'±',s.std(0).mean().round(0),end='  ')
    print()
# Drahtprofil quer: Mittel ueber viele Stellen, Speichendraht zwischen schwarz und creme, r 120..155
for k in('0001-01','0030-01','0041-01'):
    im=cv2.imread(B+R[k]['file'])[...,::-1].astype(np.float32); t=np.arange(-6,6.01,.4); H1=lage(k); prof=[]
    for j in range(20):
        w=np.radians(18*j+9); u=np.array([np.sin(w),-np.cos(w)]); n=np.array([np.cos(w),np.sin(w)]); s=1 if j%2==0 else -1   # n zeigt im Uhrzeigersinn
        for ra in np.linspace(118,156,40):
            q=ab(H1,ra*u+s*t[:,None]*n); prof.append(cv2.remap(im,q[:,0].astype(np.float32)[:,None],q[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR)[:,0])
    m=np.median(prof,0).mean(1); print(k,'mm',' '.join('%.1f:%d'%(a_,b_) for a_,b_ in zip(t,m)))
# Rauschen: Hochpass auf glatter Wand/Rahmen
for k in('0001-01','0041-01','0054-01'):
    im=cv2.imread(B+R[k]['file'],0).astype(np.float32); p=im[80:180,400:600]; print(k,'Rauschen',round(float((p-cv2.GaussianBlur(p,(0,0),2)).std()),2))
