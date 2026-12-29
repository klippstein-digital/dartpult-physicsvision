import json,math,numpy as np,cv2
B='/home/claude/fotos1/roh/DartpultTrainingsfotos/'
R={x['file'][9:16]:x for x in json.load(open(B+'fotos.json'))}
ORDER=[20,1,18,4,13,6,10,15,2,17,3,19,7,16,8,11,14,9,12,5]
def bp(i,r=170.0):
    a=math.radians(18*i+9); return (r*math.sin(a),-r*math.cos(a))
W6=np.array([bp(19),bp(4),bp(9),bp(14),bp(1),bp(11)])   # 5/20 13/6 17/3 8/11 1/18 19/7
def punkte(x): return np.array([[p['x']*x['widthPX'],p['y']*x['heightPX']] for p in x['boardPoints']])
def H4(P): return cv2.getPerspectiveTransform(np.float32(W6[:4]),np.float32(P[:4]))   # Brett->Bild
def ab(H,p): return cv2.perspectiveTransform(np.float64(p).reshape(-1,1,2),H).reshape(-1,2)
def feld(x,y):
    r=math.hypot(x,y); a=(math.degrees(math.atan2(x,-y))+9)%360; n=ORDER[int(a//18)]
    if r<=6.35: return 'BULL'
    if r<=15.9: return '25'
    if r>170: return 'MISS'
    if r>=162: return 'D%d'%n
    if 99<=r<=107: return 'T%d'%n
    return str(n)
def netz(img,H,c=(255,255,0),d=1):
    t=np.linspace(0,2*np.pi,240)
    for r in (6.35,15.9,99,107,162,170):
        q=ab(H,np.c_[r*np.sin(t),-r*np.cos(t)]); cv2.polylines(img,[np.int32(q*16)],True,c,d,cv2.LINE_AA,4)
    for i in range(20):
        q=ab(H,[np.array(bp(i))/170*15.9,bp(i)]); cv2.line(img,tuple(np.int32(q[0]*16)),tuple(np.int32(q[1]*16)),c,d,cv2.LINE_AA,4)
# Standort je Foto nach Augenschein (Brettpunkte von 0001, 0030, 0041)
def basis(k):
    n=int(k[:4]); return '0001-01' if n<=27 else '0030-01' if n<=39 else '0041-01'
def H(k): return H4(punkte(R[basis(k)]))
def mitte(code):
    if code in('25','BULL'): return (11,0)
    if code=='MISS': return None
    n=int(code.lstrip('DT')); r=166 if code[0]=='D' else 103 if code[0]=='T' else 85
    a=math.radians(18*ORDER.index(n)); return (r*math.sin(a),-r*math.cos(a))
