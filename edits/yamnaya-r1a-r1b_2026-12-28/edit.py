"""Edit: python3 edit.py still 10 50 ... | python3 edit.py seg inicio fim saida.mp4"""
import unicodedata,sys,json,subprocess,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
cv2.setNumThreads(1)
W,H,FPS,BF=960,720,30,12          # 12 quadros por batida = 150 BPM
rng=np.random.default_rng(7);TAU=2*np.pi
SP={}
def sp(n):
    if n not in SP:SP[n]=np.load(f'build/{n}.npy',mmap_mode='r')
    return SP[n]
# ---------- fundo de raios
def noise(h,w,sy,sx):
    f=np.fft.rfft2(rng.standard_normal((h,w)));y=np.fft.fftfreq(h)[:,None];x=np.fft.rfftfreq(w)[None]
    n=np.fft.irfft2(f*np.exp(-(y*sy)**2-(x*sx)**2)/(1e-3+np.hypot(y*sy,x*sx))**.6,s=(h,w));return n/n.std()
TW,TH=1024,512
def ridge(sy,sx,p):r=np.clip(1-abs(noise(TH,TW,sy,sx))*.9,0,1)**p;return r
rays=np.clip(ridge(300,14,1.6)*.5+ridge(420,60,3)*.45+ridge(170,40,6)*.8+ridge(70,22,14)*.5+np.clip(noise(TH,TW,200,34)*.2+.22,0,.6),0,1)
rays=(rays*255).astype('u1');stars=((noise(TH,TW,14,3)>3.1)*255).astype('u1')
hw,hh=W//2,H//2
yy,xx=np.mgrid[0:hh,0:hw].astype('f4');dx=xx-hw/2;dy=yy-hh/2;rr=np.hypot(dx,dy)+3
MA=(np.arctan2(dy,dx)/TAU*TW).astype('f4');ML=(-np.log(rr/300)*150).astype('f4')
core=np.clip(1-rr/330,0,1)**1.5;core=(core*150).astype('u1')
def hsv(h,s=1,v=1):
    c=cv2.cvtColor(np.uint8([[[int(h%1*180),int(s*255),int(v*255)]]]),cv2.COLOR_HSV2BGR)[0,0];return tuple(int(k) for k in c)
def ramp(h,h2):
    a=np.float32(hsv(h,1,.16));b=np.float32(hsv(h2,1,1));w=np.float32([255,255,255]);x=np.linspace(0,1,256)[:,None]
    r=np.where(x<.5,np.float32([4,2,6])*(1-x*2)+a*x*2*1.6,0)+0
    r=np.where(x<.35,a*(x/.35),np.where(x<.75,a+(b-a)*((x-.35)/.4),b+(w-b)*((x-.75)/.25)))
    return r.clip(0,255).astype('u1').reshape(256,1,3)
def tunnel(f,h,spd=9,tw=0.,h2=None,dim=1.):
    a=MA+tw*ML+f*.8;l=ML+f*spd
    g=cv2.remap(rays,a,l,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    g=cv2.addWeighted(g,1.05*dim,core,.75*dim,-12)
    s=cv2.remap(stars,a,l*1.4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);g=cv2.add(g,s//2)
    return cv2.resize(cv2.LUT(cv2.merge([g]*3),ramp(h,h+.06 if h2 is None else h2)),(W,H),interpolation=cv2.INTER_LINEAR)
# ---------- composição
def over(dst,bgr,al):
    a3=cv2.merge([al]*3);return cv2.add(cv2.multiply(dst,255-a3,scale=1/255),cv2.multiply(bgr,a3,scale=1/255))
def place(dst,im,cx,cy,size,glow=None,rot=0,alpha=1,yaw=0,gs=14):
    n=im.shape[0];m=im.shape[1];s=size/n;c,q=np.cos(rot),np.sin(rot);k=np.cos(yaw)
    M=np.float32([[s*c*k,-s*q,cx-(s*c*k*m/2-s*q*n/2)],[s*q*k,s*c,cy-(s*q*k*m/2+s*c*n/2)]])
    o=cv2.warpAffine(np.ascontiguousarray(im),M,(W,H),flags=cv2.INTER_AREA if s<.6 else cv2.INTER_LINEAR);al=o[...,3]
    if alpha<1:al=cv2.convertScaleAbs(al,alpha=alpha)
    if glow is not None:
        g=cv2.resize(al,(W//4,H//4),interpolation=cv2.INTER_AREA);g=cv2.dilate(g,np.ones((5,5),'u1'))
        g=cv2.addWeighted(cv2.GaussianBlur(g,(0,0),gs/8),.8,cv2.GaussianBlur(g,(0,0),gs/2),.9,0);g=cv2.resize(g,(W,H))
        dst=over(dst,np.full((H,W,3),glow,'u1'),g)
    return over(dst,o[...,:3],al)
FT={}
def font(n,s):
    if (n,s) not in FT:FT[n,s]=ImageFont.truetype(f'assets/{n}.ttf',s)
    return FT[n,s]
TX={}
def text(t,px=4,fn='ps2p',col=(255,255,255),chrome=True,arc=.0):
    """texto pixelado cromado, com contorno e leve curvatura"""
    k=(t,px,fn,col,chrome,arc)
    if k in TX:return TX[k]
    b=8 if fn=='ps2p' else 16;f=font(fn,b);l=t.split('\n');w=int(max(f.getlength(x) for x in l))+4;lh=b+5
    im=Image.new('1',(w,lh*len(l)+4));d=ImageDraw.Draw(im)
    for i,x in enumerate(l):
        x0=(w-f.getlength(x))//2;y0=3+i*lh
        if fn!='ps2p':d.text((x0,y0),x,font=f,fill=1);continue
        for j,c in enumerate(x):
            n=unicodedata.normalize('NFD',c);keep=c if 'Ç' in c or len(n)==1 else n[0];d.text((x0+8*j,y0+1),keep,font=f,fill=1)
            if keep!=c:d.point([(x0+8*j+u,y0-3+v) for u,v in {'\u0301':((4,0),(5,0),(3,1),(4,1)),'\u0302':((3,0),(2,1),(4,1),(3,-0),(1,2),(5,2)),'\u0303':((1,1),(2,0),(3,0),(3,1),(4,1),(5,0))}[n[1]]],fill=1)
    m=cv2.resize(np.array(im).astype('u1')*255,None,fx=px,fy=px,interpolation=cv2.INTER_NEAREST);p=px*4
    m=cv2.copyMakeBorder(m,p,p,p,p,cv2.BORDER_CONSTANT);h,w=m.shape
    if chrome:
        g=(np.arange(h)-p)%(lh*px)/(lh*px);v=np.interp(g,[0,.3,.55,.6,1],[1,.95,.62,1,.8]);c=(np.float32(col)[None,None]*v[:,None,None]).repeat(w,1)
    else:c=np.full((h,w,3),col,'f4')
    out=cv2.dilate(m,np.ones((px+3,px+3),'u1'));c*=(m[...,None]>0)
    r=np.dstack([c.clip(0,255).astype('u1'),out])
    if arc:
        y,x=np.mgrid[0:h,0:w].astype('f4');u=(x/w-.5)*2;pad=int(abs(arc)*h)+2
        r=cv2.copyMakeBorder(r,pad,pad,0,0,cv2.BORDER_CONSTANT);y,x=np.mgrid[0:r.shape[0],0:w].astype('f4');u=(x/w-.5)*2
        r=cv2.remap(r,x,y-arc*h*u*u+arc*h*.5,cv2.INTER_LINEAR)
    TX[k]=r;return r
def put(dst,t,cx,cy,px=4,s=1.,glow=(255,255,255),rot=0,alpha=1,**k):
    im=text(t,px,**k);lim=(W-50)/im.shape[1];return place(dst,im,cx,cy,im.shape[0]*min(s,lim),glow,rot,alpha,gs=8)
def pop(x):return 1+.55*np.exp(-x*9)*np.cos(x*14) if x>=0 else 0
# ---------- mapa (Natural Earth, domínio público)
def proj(lon,lat):
    a,b=np.radians(lon),np.radians(lat);a0,b0=np.radians(20),np.radians(51.5);k=np.sqrt(2/(1+np.sin(b0)*np.sin(b)+np.cos(b0)*np.cos(b)*np.cos(a-a0)))
    x=k*np.cos(b)*np.sin(a-a0);y=k*(np.cos(b0)*np.sin(b)-np.sin(b0)*np.cos(b)*np.cos(a-a0));S=900;return np.stack([W/2+x*S,H/2-y*S],-1)
def mk():
    T=json.load(open('assets/land-50m.json'));s,t=np.array(T['transform']['scale']),np.array(T['transform']['translate'])
    A=[np.cumsum(np.array(a),0)*s+t for a in T['arcs']];land=np.zeros((H,W),'u1');co=land.copy()
    for g in T['objects']['land']['geometries']:
        for poly in(g['arcs'] if g['type']=='MultiPolygon' else [g['arcs']]):
            rs=[]
            for ring in poly:
                p=np.concatenate([A[i] if i>=0 else A[~i][::-1] for i in ring]);
                if p[:,0].max()>100:p[:,0]=np.where(p[:,0]<-60,p[:,0]+360,p[:,0])
                if p[:,0].max()<-30 or p[:,1].max()<5 or p[:,0].min()>120:continue
                q=[]
                for a,b in zip(p[:-1],p[1:]):q.append(a[None] if abs(a-b).max()<2 else np.linspace(a,b,20)[:-1])
                p=np.concatenate(q);p[:,0]=p[:,0].clip(-80,130);p[:,1]=p[:,1].clip(-10,85);rs.append(np.int32(proj(p[:,0],p[:,1])*16))
            if rs:cv2.fillPoly(land,rs,255,cv2.LINE_AA,4);cv2.polylines(co,rs,True,255,2,cv2.LINE_AA,4)
    return land,co
land,coast=mk()
nz=cv2.GaussianBlur(noise(H,W,60,60).astype('f4'),(0,0),3)*26
def dist(lon,lat):
    p=proj(lon,lat);y,x=np.mgrid[0:H,0:W].astype('f4');return np.hypot(x-p[0],y-p[1])
OR=(42,48.5)
afr=np.zeros((H,W),'u1');cv2.fillPoly(afr,[np.int32(proj(*np.float64([(-25,35.9),(-5.6,35.95),(3,38),(11,37.7),(16,34.5),(33,33),(36,10),(-25,10)]).T))],1);AF=afr*999.
D0=dist(*OR)+nz
FA=AF+np.minimum.reduce([dist(*c)+nz for c in((20,53),(32,55),(14,58),(28,51),(38,56))])
FB=AF+np.minimum.reduce([dist(*c)+nz for c in((4,48),(-3,54),(-5,41),(10,50),(-7,53))])
def bez(a,c,b):
    a,c,b=[proj(*q) for q in(a,c,b)];t=np.linspace(0,1,60)[:,None];return (1-t)**2*a+2*t*(1-t)*c+t*t*b
ARA=[bez(OR,(32,53),(17,52)),bez(OR,(36,58),(25,58)),bez((25,56),(18,57),(12,59.5))]
ARB=[bez(OR,(30,44),(20,47)),bez((20,47),(12,51),(4,49)),bez((8,51),(2,54),(-3,54.5)),bez((4,48),(0,43),(-5,40))]
def arrow(d,p,k,col):
    n=int(k.clip(0,1)*59) if hasattr(k,'clip') else int(min(max(k,0),1)*59)
    if n<4:return
    q=p[:n+1];v=q[-1]-q[-4];v/=np.hypot(*v)+1e-6;u=np.array([-v[1],v[0]]);tip=q[-1]+v*12
    for c,w in(((0,0,0),13),(col,8)):cv2.polylines(d,[np.int32(q*16)],False,c,w,cv2.LINE_AA,4)
    for c,e in(((0,0,0),4),(col,0)):cv2.fillPoly(d,[np.int32(np.array([tip+v*(8+e*1.6),q[-1]-v*(6+e)+u*(17+e*1.4),q[-1]-v*(6+e)-u*(17+e*1.4)])*16)],c,cv2.LINE_AA,4)
def soft(D,r,w=30):return (np.clip((r-D)/w,0,1)*255).astype('u1')
def mapa(bg,r0,ra,rb,ka,kb,z=1.,tx=0,sx=0):
    d=cv2.addWeighted(bg,.28,bg,0,0);d=over(d,np.full((H,W,3),(46,26,34),'u1'),land)
    for D,r,c in((D0,r0,(30,190,255)),(FA,ra,(50,40,255)),(FB,rb,(255,130,30))):
        if r>0:
            m=cv2.min(soft(D,r),land);d=over(d,np.full((H,W,3),c,'u1'),cv2.convertScaleAbs(m,alpha=.8))
    g=cv2.resize(cv2.GaussianBlur(cv2.resize(coast,(W//4,H//4),interpolation=cv2.INTER_AREA),(0,0),2),(W,H))
    d=cv2.add(d,cv2.merge([g,g,cv2.convertScaleAbs(g,alpha=.7)]));d=over(d,np.full((H,W,3),(255,245,225),'u1'),coast)
    for P,k,c in((ARA,ka,(150,150,255)),(ARB,kb,(255,215,130))):
        for i,p in enumerate(P):arrow(d,p,np.float32(k-i*.45),c)
    if z!=1 or tx:M=cv2.getRotationMatrix2D((W/2,H/2),tx,z);M[0,2]+=sx;d=cv2.warpAffine(d,M,(W,H),borderMode=cv2.BORDER_REFLECT)
    return d
# ---------- marca d'água
def marca():
    f=font('ps2p',24);im=Image.new('L',(260,64));d=ImageDraw.Draw(im);d.text((88,34),'NO',font=f,fill=255,anchor='rm');d.text((136,34),'AK',font=f,fill=255,anchor='lm')
    for a,b in(((111,56),(111,8)),((111,34),(94,12)),((111,34),(128,12))):d.line([a,b],fill=255,width=6)
    m=np.array(im)[:,10:212];o=cv2.dilate(m,np.ones((5,5),'u1'));c=cv2.merge([m]*3);return np.dstack([c,o])
WM=marca()
# ---------- pós
grain=[rng.integers(0,26,(H,W,3),'u1') for _ in range(5)]
scan=np.full((H,W,3),255,'u1');scan[::3]=214
vig=np.clip(1.12-np.hypot((np.arange(W)-W/2)/W,(np.arange(H)[:,None]-H/2)/H)**2*1.1,0,1);vig=cv2.merge([(vig*255).astype('u1')]*3);scan=cv2.multiply(scan,vig,scale=1/255)
def post(d,f,hit,ca=1.,bloom=.45):
    z=1.02+.07*hit;j=9*hit;M=cv2.getRotationMatrix2D((W/2,H/2),1.2*hit*np.sin(f*2.1),z);M[0,2]+=j*np.sin(f*5.3);M[1,2]+=j*np.cos(f*4.1)
    e=(.004+.012*hit)*ca;ch=[]
    for c,k in zip(cv2.split(d),(e,0,-e)):
        N=M.copy();N[:,:2]*=1+k;N[0,2]-=k*W/2;N[1,2]-=k*H/2;ch.append(cv2.warpAffine(c,N,(W,H),borderMode=cv2.BORDER_REFLECT))
    d=cv2.merge(ch);s=cv2.resize(d,(W//4,H//4),interpolation=cv2.INTER_AREA);s=cv2.subtract(s,(70,70,70,0));s=cv2.resize(cv2.GaussianBlur(s,(0,0),5),(W,H))
    d=cv2.addWeighted(d,1,s,bloom,0);d=cv2.add(d,grain[f%5]);return cv2.multiply(d,scan,scale=1/255)
def blurzoom(d,k):
    o=d
    for i in(1,2,3):o=cv2.addWeighted(o,i/(i+1),cv2.warpAffine(d,cv2.getRotationMatrix2D((W/2,H/2),0,1+k*i),(W,H)),1/(i+1),0)
    return o
def ink(im,inv=False):
    """versão 'desenho': alto-contraste preto e branco"""
    g=cv2.cvtColor(np.ascontiguousarray(im[...,:3]),cv2.COLOR_BGR2GRAY);g=cv2.createCLAHE(3,(6,6)).apply(g);b=cv2.adaptiveThreshold(g,255,0,0,31,1)
    g=cv2.addWeighted(np.where(g>120,255,0).astype('u1'),.6,b,.4,0);return np.dstack([g,g,g,im[...,3]])
# ---------- cenas (em batidas)
CUT=[0,8,20,32,44,54,64,70,75]
WORDS=lambda b,ws:next(((w,b-s) for s,w in reversed(ws) if b>=s),(None,0))
def frame(f):
    b=f/BF;i=max(k for k in range(8) if b>=CUT[k]);t=b-CUT[i];n=int(b);fb=b-n;hit=float(np.exp(-fb*5));h=f/90.;ca=1;bl=.45
    if i==0:
        d=tunnel(f,.72+h*1.5,10,.15);k=min(1,t/7);R=sp('rider')[f%12]
        if t>2:d=place(d,R,W*(.18+.36*k),H*.56,380+330*k,hsv(h*1.5+.3),alpha=min(1,(t-2)*1.5))
        w,a=WORDS(t,((1,'5000'),(2,'YEARS'),(3,'AGO'),(4,'THEY LEFT'),(5.5,'THE STEPPE')))
        if w:d=put(d,w,W/2,H*.5 if t<4 else H*.82,9 if t<4 else 7,pop(a),hsv(h*1.5+.5))
        if t<1:d=blurzoom(d,.12*(1-t))
    elif i==1:
        d=np.full((H,W,3),(10,6,4),'u1');S=sp('skull');sw=int(f*.45)
        for x,o,s in((.08,9,520),(.92,27,520),(.5,0,640)):
            im=S[(sw+o)%36];im=ink(im) if (n%4!=3 or x!=.5) else im;d=place(d,im,W*x+(6*np.sin(f*.2)),H*.5-12,s*(1+.012*t),(120,60,30) if x!=.5 else (255,200,150),gs=10)
        for x in(.29,.71):
            c=(int(W*x),int(H*.24))
            for q in range(12):
                a=q*TAU/12+f*.03;cv2.line(d,c,(int(c[0]+54*np.cos(a)),int(c[1]+54*np.sin(a))),(200,170,150),1,cv2.LINE_AA)
            cv2.circle(d,c,54,(200,170,150),1,cv2.LINE_AA)
        if t<4:w,a,y='BEFORE THEM',t,.80
        elif t<8:w,a,y='HUNTER-\nGATHERERS',t-4,.80
        else:w,a,y='AND ANATOLIAN\nFARMERS',t-8,.80
        d=put(d,w,W/2,H*y,6,pop(a),(255,255,255));ca=2.2
    elif i==2:
        d=tunnel(f,.06+.04*np.sin(h*4),7,-.1,.13)
        if t<6:
            hd=sp('head')
            for x,o in((.14,12),(.86,24)):d=place(d,ink(hd[(f//2+o)%36]),W*x,H*.55,470,(20,60,230),alpha=.9)
            d=place(d,hd[(f//2)%36],W/2,H*.52,690*(1+.02*t),(40,170,255));d=put(d,'YAMNAYA',W/2,H*.85,9,pop(t),(0,90,255))
        elif t<9:
            d=place(d,sp('wagon')[(-f//2)%16],W*(.62-.05*(t-6)),H*.5,760,(40,200,255));d=put(d,'WHEELS + CATTLE',W/2,H*.84,7,pop(t-6),(0,120,255))
        else:
            for x,y,s in((.2,.36,330),(.82,.38,330),(.5,.52,640)):d=place(d,sp('rider')[(f+int(x*20))%12],W*(x+.03*(t-9)),H*y,s,(30,120,255))
            d=put(d,'~3300 BC',W/2,H*.86,8,pop(t-9),(0,90,255))
    elif i==3:
        bg=tunnel(f,.62+h*.3,5,.1);d=mapa(bg,40+min(t,3)*16,min(95,max(0,t-4)*24),min(105,max(0,t-6.2)*28),(t-3)/2.2,(t-4.6)/2.2,1.06+.012*t,1.6*np.sin(f*.05))
        d=put(d,'THE EXPANSION' if t<4 else 'STEPPE > EUROPE' if t<8 else 'IN UNDER\n1000 YEARS',W/2,H*.86,6,pop(t if t<4 else t-4 if t<8 else t-8),(255,90,180))
        y=int(3300-min(1,max(0,t-1)/9.5)*900)//20*20;d=put(d,f'{y} BC',W*.5,H*.2,4,1,(0,0,0))
        hit*=.5;bl=.3
    elif i in(4,5):
        A=i==4;hu=.985 if A else .58;col=(40,20,255) if A else (255,120,20);d=tunnel(f,hu+.02*np.sin(f*.1),9,.25 if A else -.25,hu+(.05 if A else -.08))
        for x in(.1,.9) if t<7 else ():d=place(d,sp('dna')[(f+int(x*10))%24],W*x,H*.5,820,col,alpha=.95)
        if t<4:
            d=place(d,sp('r1a' if A else 'r1b')[f%30],W/2,H*.46,820*pop(t),col,gs=26);d=put(d,'PATERNAL LINE',W/2,H*.83,5,pop(t-1) if t>1 else .01,col)
        elif t<7:
            d=place(d,sp('pota' if A else 'potb')[f%24],W/2,H*.45,600*pop(t-4),col);d=put(d,'CORDED\nWARE' if A else 'BELL\nBEAKER',W/2,H*.83,6,pop(t-4),col)
        else:
            d=mapa(d,0,88 if A else 0,0 if A else 100,0,0,1.3,0,-60 if A else 130)
            d=put(d,'STRONG IN THE EAST' if A else 'STRONG IN THE WEST',W/2,H*.86,6,pop(t-7),col);d=put(d,'R1a' if A else 'R1b',W/2,H*.27,10,pop(t-7),col);bl=.3
    elif i==5+1:
        k=int(t);w=['MOTHER','MUTTER','MATER','MÃE','MADAR','MATKA'][k];la=['ENGLISH','GERMAN','LATIN','PORTUGUESE','PERSIAN','POLISH'][k];d=tunnel(f,k*.17+.05,16,.3*(-1)**k,k*.17+.2)
        q=[('head',(f//2+8)%36,720),('rider',f%12,760),('skull',(f//2)%36,640)][k%3];im=sp(q[0])[q[1]];d=place(d,ink(im) if k%2 else im,W/2,H*.48,q[2],hsv(k*.17+.5));d=put(d,w,W/2,H*.8,10,pop(fb),hsv(k*.17+.6));d=put(d,la,W/2,H*.92,3,1,(0,0,0));ca=1.8
    else:
        d=np.zeros((H,W,3),'u1');gy=np.linspace(0,1,H)[:,None]**2;d[:]=(np.stack([46+60*gy,22+26*gy,18+34*gy],-1)).astype('u1')
        cv2.circle(d,(W//2,int(H*.46)),150,(150,175,215),-1,cv2.LINE_AA);d=cv2.GaussianBlur(d,(0,0),3)
        X=np.arange(0,W+8,8);Y=H*.66+10*np.sin(X/90)-95*np.exp(-((X-W*.78)/120)**2);cv2.fillPoly(d,[np.int32(np.concatenate([np.stack([X,Y],1),[[W,H],[0,H]]]))],(16,8,8),cv2.LINE_AA)
        im=np.array(sp('rider')[(f//2)%12]);im[...,:3]=(14,7,7);d=place(d,im,W*(.42+.02*t),H*.52,300)
        s=np.random.default_rng(3).random((90,3));
        for a,c,e in s:cv2.circle(d,(int((a*W+f*(.5+e))%W),int((c*H+f*(1+2*e))%H)),1+int(e*2),(170,170,180),-1,cv2.LINE_AA)
        d=put(d,'the steppe still speaks',W/2,H*.8,4,1,(200,160,140),alpha=min(1,t),fn='vt323',chrome=False);d=put(d,'in your language',W/2,H*.9,4,1,(200,160,140),alpha=float(np.clip(t-1.2,0,1)),fn='vt323',chrome=False)
        hit=0;ca=.7
    d=post(d,f,hit if i else hit*.7,ca,bl)
    if i and t<.55:d=cv2.addWeighted(blurzoom(d,.1*(1-t)),1-.9*(1-t/.55),np.full_like(d,255),.9*(1-t/.55),0)
    d=place(d,WM,W/2,H*.062,58,(0,0,0),alpha=.88,gs=6)
    if f>=885:d=cv2.convertScaleAbs(d,alpha=(900-f)/15)
    return d
if __name__=='__main__':
    if sys.argv[1]=='still':
        fs=[int(x) for x in sys.argv[2:]];o=[cv2.resize(frame(f),(640,480),interpolation=cv2.INTER_AREA) for f in fs];r=4 if len(o)>9 else 3
        o+=[o[0]*0]*(-len(o)%r);cv2.imwrite('build/still.jpg',np.vstack([np.hstack(o[k:k+r]) for k in range(0,len(o),r)]))
    else:
        a,b,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        p=subprocess.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -crf 20 -preset veryfast -pix_fmt yuv420p {out}'.split(),stdin=subprocess.PIPE)
        for f in range(a,b):p.stdin.write(cv2.cvtColor(frame(f),cv2.COLOR_BGR2RGB).tobytes())
        p.stdin.close();sys.exit(p.wait())
