# Brettlage je Foto: gemaltes Normbrett (kein Referenzfoto) auf das Bild ausrichten
import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
from brett import *; from spitzen import P,WAHR
S=4; N=int(2*190*S)
def vorlage():
    t=np.zeros((N,N,3),np.float32); y,x=np.mgrid[0:N,0:N]; X=(x+.5)/S-190; Y=(y+.5)/S-190
    r=np.hypot(X,Y); a=(np.degrees(np.arctan2(X,-Y))+9)%360; i=(a//18).astype(int)%20; g=i%2==1
    C=np.array([205,205,215.]);K=np.array([40,40,45.]);RO=np.array([45,40,220.]);GR=np.array([60,150,75.])
    t[:]=K; innen=r<170; t[innen&g]=C[::1]*[.65,.85,1]; ring=((r>=99)&(r<=107))|((r>=162)&(r<=170)); t[ring&g]=GR; t[ring&~g]=RO; t[r<15.9]=GR; t[r<6.35]=RO
    return t,(r<176).astype(np.uint8)*255
T,M=vorlage(); Tg=cv2.GaussianBlur(cv2.cvtColor(T.astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),3)
A=np.array([[S,0,190*S-.5],[0,S,190*S-.5],[0,0,1.]])
def fein(k,im):
    H0=H(k); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    if k in('0026-01','0027-01'): g=np.clip(g.astype(float)*6,0,255).astype(np.uint8)
    inv=A@np.linalg.inv(H0); w=cv2.warpPerspective(g,inv,(N,N),flags=cv2.INTER_AREA); w=cv2.GaussianBlur(w,(0,0),3)
    W=np.eye(3,dtype=np.float32)
    cc,W=cv2.findTransformECC(Tg,w,W,cv2.MOTION_HOMOGRAPHY,(3,200,1e-7),M,1)
    return H0@np.linalg.inv(A)@W.astype(float)@A,cc
if __name__=='__main__':
    aus={}; 
    for k in R:
        im=cv2.imread(B+R[k]['file']); H1,cc=fein(k,im); d=ab(H1,W6)-ab(H(k),W6); aus[k]=H1.tolist()
        z='%s cc%.3f Verschiebung %4.1f px (max %4.1f)'%(k,cc,np.linalg.norm(d.mean(0)),np.linalg.norm(d,axis=1).max())
        if k in P:
            x,y=ab(np.linalg.inv(H1),[P[k][:2]])[0]; f=feld(x,y); w=(WAHR.get(k) or R[k]['darts'])[0]
            z+='  (%6.1f,%6.1f) %-4s eingetippt %-4s %s'%(x,y,f,w,'' if f==w else '<<<<')
        print(z)
    json.dump(aus,open('/home/claude/fotos1/lage.json','w'))
