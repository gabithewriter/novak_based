"""Esculpe as figuras 3D e salva em build/*.npy (BGRA)."""
import numpy as np,subprocess,sys,cv2
from PIL import Image,ImageDraw,ImageFont
B='build/'
f=ImageFont.truetype('assets/ps2p.ttf',150)
for n,t in((6,'R1a'),(7,'R1b')):
    im=Image.new('L',(600,600));ImageDraw.Draw(im).text((300,300),t,font=f,fill=255,anchor='mm')
    m=(np.array(im)>127).astype('u1')
    (((cv2.distanceTransform(1-m,2,5)-cv2.distanceTransform(m,2,5))*2.4/600).astype('f4')).tofile(B+f'sdf{n}.raw')
for ob,name,N,F in((0,'head',600,36),(1,'rider',600,12),(2,'wagon',520,16),(3,'pota',480,24),(4,'potb',480,24),(5,'dna',480,24),(6,'r1a',560,30),(7,'r1b',560,30),(8,'skull',560,36)):
    if len(sys.argv)>1 and name not in sys.argv[1:]:continue
    a=[B+'sculpt',str(ob),str(N),str(F),B+'t.raw']+([B+f'sdf{ob}.raw','600','600'] if ob in(6,7) else [])
    subprocess.run(a,check=True)
    np.save(B+name+'.npy',np.fromfile(B+'t.raw','u1').reshape(F,N,N,4)[...,[2,1,0,3]])
