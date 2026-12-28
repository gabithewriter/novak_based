"""Salva em 'banco de dados/' todas as imagens usadas no edit (PNG transparente)."""
import os,numpy as np,cv2,edit
D='../../banco de dados/yamnaya-r1a-r1b';N={'head':'guerreiro-yamnaya','rider':'cavaleiro-com-lanca','wagon':'carroca','pota':'ceramica-cordada','potb':'vaso-campaniforme','dna':'dna','r1a':'letreiro-r1a','r1b':'letreiro-r1b','skull':'cranio-cacador-coletor'}
for k,n in N.items():
    p=f'{D}/{n}';os.makedirs(p,exist_ok=True)
    for i,im in enumerate(np.load(f'build/{k}.npy')):
        cv2.imwrite(f'{p}/{n}-{i+1:02d}.png',im)
        if k in('head','skull','rider'):
            q=f'{D}/{n}-desenho';os.makedirs(q,exist_ok=True);cv2.imwrite(f'{q}/{n}-desenho-{i+1:02d}.png',edit.ink(im))
c=edit.coast;l=edit.land
cv2.imwrite(f'{D}/mapa-europa.png',np.dstack([np.where(c>0,255,60).astype('u1')]*3+[cv2.max(l,c)]))
cv2.imwrite(f'{D}/marca-dagua-novak.png',edit.WM)
