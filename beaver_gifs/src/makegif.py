import numpy as np, os
from PIL import Image
from anim import NAMES
OUT='/home/user/hello-world/beaver_gifs'; os.makedirs(OUT,exist_ok=True)
A=[np.load(f'frames/{n}.npy') for n in NAMES]
# 24 fps in GIF centiseconds: 40 frames x 40ms + 8 x 50ms = 2000ms
dur=[50 if i%6==5 else 40 for i in range(48)]; assert sum(dur)==2000
# one global palette from samples of every animation
samp=np.concatenate([a[i] for a in A for i in range(0,48,6)],0)
pal=Image.fromarray(samp).quantize(colors=255,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
p=pal.getpalette()[:255*3]+[239,241,254]   # exact background colour as entry 255
palimg=Image.new('P',(1,1)); palimg.putpalette(p)
def q(fr): return Image.fromarray(fr).quantize(palette=palimg,dither=Image.Dither.NONE)
def save(frames,path):
    ims=[q(f) for f in frames]
    ims[0].save(path,save_all=True,append_images=ims[1:],duration=dur,loop=0,disposal=1,optimize=False)
for n,a in zip(NAMES,A): save(a,f'{OUT}/{n}.gif')
grid=np.zeros((48,1092,1092,3),np.uint8)
for k,a in enumerate(A):
    r,c=divmod(k,3); grid[:,r*364:(r+1)*364,c*364:(c+1)*364]=a
save(grid,f'{OUT}/all_9_grid.gif')
