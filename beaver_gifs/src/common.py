import numpy as np, cv2
from PIL import Image
from scipy import ndimage as ndi
S=364; M=40; P=S+2*M
SH=np.array(Image.open('sheet.webp').convert('RGB')).astype(np.float32)
BG=np.array([239,241,254],np.float32)
H,W=SH.shape[:2]
def cell(k):
    r,c=divmod(k,3)
    x0,y0=c*S-M,r*S-M
    pad=np.full((P,P,3),BG,np.float32)
    xs0,ys0=max(x0,0),max(y0,0); xs1,ys1=min(x0+S+2*M,W),min(y0+S+2*M,H)
    pad[ys0-y0:ys1-y0, xs0-x0:xs1-x0]=SH[ys0:ys1,xs0:xs1]
    return pad
def masks(im):
    d=np.abs(im-BG).sum(2); ch=im[...,2]-(im[...,0]+im[...,1])/2
    strong=(ch>50)|(d>200)
    lab,n=ndi.label(strong); sizes=ndi.sum(strong,lab,range(1,n+1))
    body=ndi.binary_fill_holes(lab==np.argmax(sizes)+1)
    weak=(d>12)&~ndi.binary_dilation(body,iterations=2)&(ch<50)
    ys,xs=np.nonzero(body); feet=ys.max()
    sh=weak.copy(); sh[:feet-40]=False
    lab2,n2=ndi.label(sh); s2=ndi.sum(sh,lab2,range(1,n2+1)); shm=lab2==(np.argmax(s2)+1)
    sy,sx=np.nonzero(shm)
    ctr=((sx.min()+sx.max())/2,(sy.min()+sy.max())/2)
    return body,shm,ctr,d,feet
