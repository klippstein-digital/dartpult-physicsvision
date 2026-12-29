import sys; sys.path.insert(0,'/home/claude/fotos1/skripte')
from messen import lage; from brett import *; from spitzen import P,WAHR
aus=[]
for k,x in R.items():
    b=ab(lage(k),W6)/[1080,1920]; e=dict(file=x['file'],darts=WAHR.get(k,x['darts']),brettpunkte=[[round(float(v),5) for v in q] for q in b],standort={'0001-01':1,'0030-01':2,'0041-01':3}[basis(k)],pfeile='gelb-schwarz' if int(k[:4])>=42 else 'hell')
    e['dartpunkte']=[[round(P[k][0]/1080,5),round(P[k][1]/1920,5)]] if k in P else []
    if k in P: e['unsicherheit_px']=P[k][2]
    a=[]
    if k in WAHR: a.append('Ergebnis berichtigt, eingetippt war '+(' '.join(x['darts']) or 'leeres Brett'))
    if k in('0028-01','0029-01','0040-01'): a.append('Brettpunkte vom richtigen Standort übernommen')
    if k in('0026-01','0027-01'): a.append('fast schwarz, nicht ausgewertet')
    if a: e['hinweis']=a
    aus.append(e)
json.dump(aus,open('/home/claude/fotos1/label_berichtigt.json','w'),ensure_ascii=False,indent=0)
