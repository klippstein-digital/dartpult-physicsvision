"""Netz der Studie mit zusätzlicher grober Stufe (1/16): sieht den ganzen Pfeil statt nur die Umgebung der Spitze. Eigener Entwurf, keine fremden Gewichte."""
import jax,jax.numpy as jnp,numpy as np,net
from net import conv,up
G=[(3,64,96),(3,96,96),(3,96,96),(3,96,96),(3,96,96),(1,96,64)]
def erweitern(p,seed=3):
    ks=jax.random.split(jax.random.PRNGKey(seed),len(G)); q=[(jax.random.normal(k,(n,n,a,b))*np.sqrt(2/(n*n*a)),jnp.zeros(b)) for k,(n,a,b) in zip(ks,G)]
    q[-1]=(q[-1][0]*0,q[-1][1]); q[2]=(q[2][0]*.3,q[2][1]); q[4]=(q[4][0]*.3,q[4][1]); return list(p)+q
def forward(p,x):
    x=x/255.0-0.45; r=lambda i,x,s=1:jax.nn.relu(conv(x,p[i][0],s)+p[i][1]); a=r(0,x); b=r(2,r(1,a,2)); c=r(4,r(3,b,2)); d=r(6,r(5,c,2)); d=d+r(7,d)
    e=r(15,d,2); e=e+r(17,r(16,e)); e=e+r(19,r(18,e)); d=d+up(conv(e,p[20][0])+p[20][1])
    c=r(9,up(r(8,d))+c); b=r(11,up(r(10,c))+b); y=r(13,up(r(12,b))+a); return conv(y,p[14][0])+p[14][1]
