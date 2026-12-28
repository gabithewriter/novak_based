"""Trilha original sintetizada, 150 BPM, 30 s."""
import numpy as np,wave
sr=44100;N=sr*30;bt=int(sr*.4);rng=np.random.default_rng(4);L=np.zeros(N+sr*3);R=L.copy()
def put(x,b,g=1,pan=0):
    i=int(b*bt);x=x[:max(0,len(L)-i)]*g;L[i:i+len(x)]+=x*(1-max(0,pan));R[i:i+len(x)]+=x*(1+min(0,pan))
t=lambda d:np.arange(int(sr*d))/sr
def kick():
    u=t(.34);return np.tanh(4*np.sin(2*np.pi*(47*u+22*(1-np.exp(-u*28))/1.4))*np.exp(-u*7))*.8
def clap():
    u=t(.22);n=np.diff(rng.standard_normal(len(u)+1));return n*np.exp(-u*20)*.35
def hat(d=.05):
    u=t(d);n=np.diff(rng.standard_normal(len(u)+2),2);return n*np.exp(-u*70)*.1
def bell(m,d=.36):
    f=440*2**((m-69)/12);u=t(d);x=np.sign(np.sin(2*np.pi*f*u))+np.sign(np.sin(2*np.pi*f*1.482*u));return np.tanh(x*np.exp(-u*9)*1.4)*np.minimum(1,(d-u)*60)*.17
def bass(m,d=.38):
    f=440*2**((m-69)/12);u=t(d);return np.tanh(3.2*np.sin(2*np.pi*f*u+1.5*np.sin(2*np.pi*f*u)*np.exp(-u*6)))*np.exp(-u*3)*np.minimum(1,(d-u)*80)*.42
def boom():
    u=t(1.6);return (np.tanh(3*np.sin(2*np.pi*(34*u+14*(1-np.exp(-u*9)))))*np.exp(-u*2.6)*.7+np.convolve(rng.standard_normal(len(u)),np.ones(12)/12,'same')*np.exp(-u*5)*.8)
def rise(b):
    u=t(b*.4);k=u/u[-1];return np.diff(rng.standard_normal(len(u)+1))*k**3*.22+np.sin(2*np.pi*(180*u+500*u*u/u[-1]))*k**2*.1
def pad(ms,d):
    u=t(d);x=sum(np.sin(2*np.pi*440*2**((m+dt-69)/12)*u+p) for m in ms for dt,p in((0,0),(.07,1),(-.07,2)));return x*np.minimum(1,u/.4)*np.minimum(1,(d-u)/.9)*.028
cuts=[0,8,20,32,44,54,64,70]
mel=[69,None,69,72,None,69,76,75, 69,None,69,72,74,72,67,None]
root=[33,33,29,31]
for c in cuts: put(boom(),c,.9)
for a in cuts[1:]: put(rise(2),a-2)
put(pad([45,57,60,64],3.4),0);put(pad([45,52,57,60],5),8)
for b in range(70):
    r=root[(b//4)%4];full=b>=4 and not 8<=b<12
    if full:
        put(kick(),b);put(bass(r+12),b+.5)
        if b%4==3:put(kick(),b+.75,.7)
        if b%2:put(clap(),b)
        for h in(0,.25,.5,.75):put(hat(),b+h,1 if h==.5 else .6,.3 if h%.5 else -.3)
    if b>=20:
        for k in(0,.5):
            n=mel[int((b+k)*2)%16]
            if n:put(bell(n+(12 if b>=64 and k else 0)),b+k,1,.25 if k else -.25)
    elif 4<=b<8:put(bell(69+[0,3,7,12][b-4]),b)
put(pad([45,57,64,69,72],3.2),69.8,2.2)
x=np.stack([L,R],1)[:N];e=np.ones(N);e[-sr:]=np.linspace(1,0,sr)**1.5
x=np.tanh(x*1.15)*e[:,None];x*=.89/abs(x).max()
w=wave.open('build/trilha.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((x*32767).astype('<i2').tobytes())
