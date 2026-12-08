from common import *
import math, os, sys
NF=48
T=[i/(NF-1) for i in range(NF)]      # frame 0 == frame 47 exactly
OUT=sys.argv[1] if len(sys.argv)>1 else 'out'
os.makedirs(OUT,exist_ok=True)
SDELTA=np.array([36.3,33.0,18.4],np.float32)
AX,AY=167,302   # anchor (shadow centre) in the 364x364 output
Yg,Xg=np.mgrid[0:P,0:P].astype(np.float32)

def cosb(t,f=1,ph=0):   # 0..1..0 bump, zero velocity at t=0
    return (1-math.cos(2*math.pi*(f*t+ph)))/2
def smooth(x): x=np.clip(x,0,1); return x*x*(3-2*x)

def shadow_img(cx,cy,sx=1.0,alpha=1.0):
    ss=4
    rx,ry=104.5*sx,13*sx
    img=np.zeros((P*ss,P*ss),np.uint8)
    cv2.ellipse(img,(int(round(cx*ss+ss/2)),int(round(cy*ss+ss/2))),(int(rx*ss),int(ry*ss)),0,0,360,255,-1,cv2.LINE_AA)
    a=cv2.resize(img.astype(np.float32)/255,(P,P),interpolation=cv2.INTER_AREA)
    a=cv2.GaussianBlur(a,(0,0),0.6)
    return a*alpha

def poly_w(pts,sigma):
    m=np.zeros((P,P),np.float32)
    cv2.fillPoly(m,[np.array([(x+M,y+M) for x,y in pts],np.int32)],1.0)
    return cv2.GaussianBlur(m,(0,0),sigma)

def sample(img,qx,qy,order=1):
    return ndi.map_coordinates(img,[qy,qx],order=order,mode="nearest").astype(np.float32)

class Cell:
    def __init__(s,k):
        s.k=k; im=cell(k); s.im=im
        body,shm,(cx,cy),d,feet=masks(im)
        s.cx,s.cy,s.feet=cx,cy,feet
        a=ndi.binary_dilation(body,iterations=1).astype(np.float32)
        a=cv2.GaussianBlur(a,(0,0),0.6); a=np.maximum(a,body.astype(np.float32))
        s.rgb=im.copy(); s.alpha=a
        s.body=body
    # ---------- face ops (in source space) ----------
    def eye_mask(s,box):
        x0,y0,x1,y1=[v+M for v in box]
        im=s.im; lum=im.mean(2)
        sub=np.zeros((P,P),bool)
        reg=(lum<120)|((im[...,0]>200)&(im[...,1]>200))
        sub[y0:y1,x0:x1]=reg[y0:y1,x0:x1]
        lab,n=ndi.label(sub); sz=ndi.sum(sub,lab,range(1,n+1))
        m=lab==(np.argmax(sz)+1)
        m=ndi.binary_fill_holes(ndi.binary_closing(m,iterations=2))
        return m
    def setup_blink(s,boxes):
        s.eyes=[]
        for b in boxes:
            m=s.eye_mask(b)
            ys,xs=np.nonzero(m)
            ring=ndi.binary_dilation(m,iterations=7)&~ndi.binary_dilation(m,iterations=3)
            skin=np.median(s.im[ring],axis=0)
            lum=s.im.mean(2)
            navy=np.median(s.im[m&(lum<70)],axis=0)
            y0,y1=ys.min(),ys.max()
            s.eyes.append(dict(m=cv2.GaussianBlur(ndi.binary_dilation(m,iterations=3).astype(np.float32),(0,0),0.7),
                               y0=y0,y1=y1,yc=y0+0.62*(y1-y0),xc=(xs.min()+xs.max())/2,hw=(xs.max()-xs.min())/2,skin=skin,navy=navy))
    def blink(s,rgb,o):
        if o>=0.985: return rgb
        out=rgb.copy()
        for e in s.eyes:
            k=1-o
            # lids follow a gentle downward curve
            curve=3.0*(1-np.clip(((Xg-e['xc'])/e['hw'])**2,0,1))
            yt=e['y0']-4+k*(e['yc']-e['y0']+4)+curve*k+1.5*k
            yb=e['y1']+4-k*(e['y1']+4-e['yc'])+curve*k-1.5*k
            cov=np.clip(yt-Yg+0.5,0,1)+np.clip(Yg-yb+0.5,0,1)
            cov=np.clip(cov,0,1)*e['m']
            out=out*(1-cov[...,None])+e['skin']*cov[...,None]
            lw=1.6
            ym=(yt+yb)/2; ytl=np.minimum(yt,ym); ybl=np.maximum(yb,ym)
            ln=np.maximum(np.clip(lw-np.abs(Yg-ytl),0,1),np.clip(lw-np.abs(Yg-ybl),0,1)*min(1,k*1.5))*e['m']
            out=out*(1-ln[...,None])+e['navy']*ln[...,None]
        return out
    def setup_iris(s,boxes):
        s.irises=[]
        for b in boxes:
            m=s.eye_mask(b)
            inner=ndi.binary_erosion(m,iterations=3)
            lum=s.im.mean(2)
            iris=inner&(lum<150)
            lab,n=ndi.label(iris); sz=ndi.sum(iris,lab,range(1,n+1)); iris=lab==(np.argmax(sz)+1)
            iris=ndi.binary_fill_holes(iris)&inner
            irisd=ndi.binary_dilation(iris,iterations=1)&inner
            fill=cv2.inpaint(np.clip(s.rgb,0,255).astype(np.uint8),ndi.binary_dilation(irisd,iterations=1).astype(np.uint8),6,cv2.INPAINT_TELEA).astype(np.float32)
            s.irises.append(dict(inner=inner,iris=iris,irisd=ndi.binary_dilation(irisd,iterations=1),fill=fill))
    def iris_shift(s,rgb,dx,dy=0.0):
        out=rgb.copy()
        for e in s.irises:
            inn=e['inner']
            out[e['irisd']]=e['fill'][e['irisd']]
            f=cv2.GaussianBlur(e['iris'].astype(np.float32),(0,0),0.6)
            fs=sample(f,Xg-dx,Yg-dy)*inn
            cols=np.stack([sample(rgb[...,c],Xg-dx,Yg-dy) for c in range(3)],-1)
            out=out*(1-fs[...,None])+cols*fs[...,None]
        return out
    def setup_sparkle(s,boxes):
        lum=s.im.mean(2)
        s.sparks=[]
        hm=np.zeros((P,P),np.uint8)
        for b in boxes:
            x0,y0,x1,y1=[v+M for v in b]
            m=np.zeros((P,P),bool); m[y0:y1,x0:x1]=lum[y0:y1,x0:x1]>110
            md=ndi.binary_dilation(m,iterations=1)
            irisl=np.median(lum[md&~m]) if (md&~m).any() else 60
            a=np.clip((lum-irisl)/(250-irisl),0,1)*md
            ys,xs=np.nonzero(m)
            s.sparks.append(dict(a=a.astype(np.float32),cx=xs.mean(),cy=ys.mean(),md=md))
            hm|=ndi.binary_dilation(md,iterations=1).astype(np.uint8)
        s.nospark=cv2.inpaint(np.clip(s.rgb,0,255).astype(np.uint8),hm,4,cv2.INPAINT_TELEA).astype(np.float32)
        s.sparkm=hm.astype(bool)
    def sparkle(s,rgb,scales):
        out=rgb.copy(); out[s.sparkm]=s.nospark[s.sparkm]
        for sp,sc in zip(s.sparks,scales):
            qx=sp['cx']+(Xg-sp['cx'])/sc; qy=sp['cy']+(Yg-sp['cy'])/sc
            a=sample(sp['a'],qx,qy)
            out=out*(1-a[...,None])+np.array([252,252,255],np.float32)*a[...,None]
        return out
    # ---------- props ----------
    def extract_props(s,boxes):
        s.props=[]
        d=np.abs(s.im-BG).sum(2)
        for b in boxes:
            x0,y0,x1,y1=[v+M for v in b]
            x0-=3;y0-=3;x1+=3;y1+=3
            sub=s.im[y0:y1,x0:x1]; dd=d[y0:y1,x0:x1]
            i=np.unravel_index(np.argmax(dd),dd.shape)
            col=sub[i]; dmax=dd[i]
            a=np.clip(dd/dmax,0,1); a[dd<6]=0
            s.props.append(dict(rgb=np.broadcast_to(col,sub.shape).copy(),a=a,x=x0,y=y0))
    # ---------- warp ----------
    def warp(s,rgb,glob=None,stretch=None,parts=()):
        qx,qy=Xg.copy(),Yg.copy()
        if glob:
            sx,sy,th,tx,ty=glob
            bx,by=s.cx,s.feet
            px,py=qx-bx-tx,qy-by-ty
            c,sn=math.cos(-th),math.sin(-th)
            rx,ry=c*px-sn*py,sn*px+c*py
            qx,qy=rx/sx+bx,ry/sy+by
        if stretch:
            A,yn,e=stretch       # head lift px, neck y (cell), chest widen frac
            yb=s.feet; yn=yn+M
            w=smooth((yb-qy)/(yb-yn))
            qy=qy+A*w
            wc=np.clip(1-np.abs(qy-(yn+yb)/2)/((yb-yn)/2+10),0,1)
            qx=qx-e*wc*(qx-(s.cx))
        for (wimg,(pxc,pyc),th,dx,dy) in parts:
            w=sample(wimg,qx,qy)
            pxc+=M;pyc+=M
            px,py=qx-pxc-dx,qy-pyc-dy
            c,sn=math.cos(-th),math.sin(-th)
            lx,ly=c*px-sn*py+pxc,sn*px+c*py+pyc
            qx=qx+w*(lx-qx); qy=qy+w*(ly-qy)
        pre=np.concatenate([rgb*s.alpha[...,None],s.alpha[...,None]],-1)
        o=cv2.remap(pre.astype(np.float32),qx.astype(np.float32),qy.astype(np.float32),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        o=np.clip(o,0,None); o[...,3]=np.clip(o[...,3],0,1)
        o[...,:3]=np.minimum(o[...,:3],255*o[...,3:4]+0)
        return o
    def compose(s,char,sh_scale=1.0,sh_alpha=1.0,behind=(),front=()):
        img=np.broadcast_to(BG,(P,P,3)).copy()
        a=shadow_img(s.cx,s.cy,sh_scale,sh_alpha)
        img-=a[...,None]*SDELTA
        for (pr,x,y,al,sc) in behind: img=s._paste(img,pr,x,y,al,sc)
        img=img*(1-char[...,3:4])+char[...,:3]
        for (pr,x,y,al,sc) in front: img=s._paste(img,pr,x,y,al,sc)
        ox=int(round(s.cx))-AX; oy=int(round(s.cy))-AY
        return np.clip(img[oy:oy+S,ox:ox+S],0,255).astype(np.uint8)
    def _paste(s,img,pr,x,y,al,sc):
        if al<=0.001: return img
        h,w=pr['a'].shape
        cxp,cyp=pr['x']+w/2,pr['y']+h/2
        nx,ny=cxp+x,cyp+y
        qx=(Xg-nx)/sc+w/2-0.5; qy=(Yg-ny)/sc+h/2-0.5
        a=ndi.map_coordinates(pr['a'],[qy,qx],order=1,mode='constant',cval=0)*al
        col=pr['rgb'][0,0]
        return img*(1-a[...,None])+col*a[...,None]

def blink_open(t,tc=0.55,dur=0.11):
    x=abs(t-tc)/(dur/2)
    if x>=1: return 1.0
    return 1-math.cos(x*math.pi/2)**2*0.92  # min openness 0.08

def eyeboxes(*sc):  # sclera bbox -> eye bbox
    return [(x0-6,y0-6,x1+6,y1+6) for (x0,y0,x1,y1) in sc]

# ================= cells =================
def c1():
    c=Cell(0); c.setup_blink(eyeboxes((139,154,192,205),(219,154,272,205)))
    tail=poly_w([(304,150),(380,150),(380,320),(300,320),(296,290),(300,200)],5)
    fr=[]
    for t in T:
        b=cosb(t)
        rgb=c.blink(c.rgb,blink_open(t))
        th=math.radians(3.0)*math.sin(2*math.pi*t)
        ch=c.warp(rgb,stretch=(4.5*b,238,0.012*b),parts=[(tail,(302,300),-th,0,-4.5*b*0)])
        fr.append(c.compose(ch))
    return fr
def c2():
    c=Cell(1)
    arm=poly_w([(40,170),(84,170),(90,232),(40,232)],4)
    fr=[]
    for t in T:
        th=math.radians(6)*math.sin(2*math.pi*2*t)
        b=cosb(t,2)
        ch=c.warp(c.rgb,stretch=(-2.5*b,235,-0.008*b),parts=[(arm,(92,222),th,0,0)])
        fr.append(c.compose(ch))
    return fr
def c3():
    c=Cell(2); c.setup_iris(eyeboxes((82,160,128,205),(159,163,208,212)))
    head=np.zeros((P,P),np.float32); head[:215+M]=1; head=cv2.GaussianBlur(head,(0,0),14)
    fr=[]
    for t in T:
        rgb=c.iris_shift(c.rgb,-2.0*math.sin(2*math.pi*t))
        tilt=math.radians(3.5)*math.sin(2*math.pi*t)
        sway=math.radians(1.2)*math.sin(2*math.pi*t+0.6)
        ch=c.warp(rgb,glob=(1,1,sway,0,0),parts=[(head,(150,240),tilt,0,0)])
        fr.append(c.compose(ch))
    return fr
CONF=[(156,53,166,65),(248,60,260,71),(311,74,322,88),(92,76,100,87),(336,104,350,116),(63,112,71,120),(85,133,98,148),(336,133,344,142),(309,137,318,146),(52,155,64,162),(58,217,69,228),(77,236,89,250)]
def c4():
    c=Cell(3); c.extract_props(CONF)
    rng=np.random.default_rng(3)
    ph=rng.permutation(len(CONF))/len(CONF)
    sw=rng.uniform(0,1,len(CONF))
    fr=[]
    D=34
    for t in T:
        u=(2*t)%1.0
        # bounce: contact u in [0,.22] (squash), air otherwise
        if u<0.22:
            v=u/0.22; g=math.sin(math.pi*v); h=0
            sx,sy=1+0.03*g,1-0.04*g
        else:
            v=(u-0.22)/0.78; h=9*4*v*(1-v)
            st=math.sin(math.pi*v)*0.5*(1-abs(2*v-1))**0.5
            sx,sy=1-0.012*math.cos(math.pi*v)**2*(v<0.5),1+0.02*math.cos(math.pi*v)**2*(v<0.5)
        ch=c.warp(c.rgb,glob=(sx,sy,0,0,-h))
        beh=[]
        for i,p in enumerate(c.props):
            q=(t+ph[i])%1.0
            al=min(1,q/0.18,(1-q)/0.18)
            beh.append((p,2.5*math.sin(2*math.pi*(t+sw[i])),D*(q-0.5),max(al,0),1))
        fr.append(c.compose(ch,sh_scale=1-0.06*h/9,sh_alpha=1-0.25*h/9,behind=beh))
    return fr
def c5():
    c=Cell(4)
    head=np.zeros((P,P),np.float32); head[:205+M]=1; head=cv2.GaussianBlur(head,(0,0),12)
    fr=[]
    for t in T:
        b=cosb(t)
        nod=1.8*cosb(t,2)
        ch=c.warp(c.rgb,stretch=(5.5*b,222,0.012*b),parts=[(head,(182,200),math.radians(1.2)*math.sin(4*math.pi*t),0,nod)])
        fr.append(c.compose(ch))
    return fr
def c6():
    c=Cell(5); c.setup_blink(eyeboxes((78,131,128,179),(157,137,210,190)))
    arm=poly_w([(5,165),(50,165),(56,228),(5,228)],4)
    tail=poly_w([(252,140),(330,140),(330,300),(250,300),(246,260),(250,190)],5)
    fr=[]
    for t in T:
        rgb=c.blink(c.rgb,blink_open(t,0.62))
        b=cosb(t,2)
        ch=c.warp(rgb,parts=[(arm,(58,210),math.radians(-3)*b,0,-3.5*b),(tail,(252,278),-math.radians(3)*math.sin(2*math.pi*t),0,0)])
        fr.append(c.compose(ch))
    return fr
def c7():
    c=Cell(6)
    c.setup_sparkle([(166,134,177,146),(239,133,250,145)])
    fr=[]
    for t in T:
        # hop once: crouch 0-.15, air .15-.65, land squash .65-.85
        if t<0.15: v=t/0.15; g=math.sin(math.pi*v)*0.6; h=0; sx,sy=1+0.02*g,1-0.03*g
        elif t<0.65:
            v=(t-0.15)/0.5; h=8*4*v*(1-v); s_=0.02*math.cos(math.pi*v)**2*(v<0.5); sx,sy=1-s_*0.6,1+s_
        elif t<0.85: v=(t-0.65)/0.2; g=math.sin(math.pi*v); h=0; sx,sy=1+0.03*g,1-0.04*g
        else: h=0; sx=sy=1
        sp1=1-0.45*cosb(t,2)
        sp2=1-0.45*cosb(t,2,0.25)
        rgb=c.sparkle(c.rgb,[sp1,sp2])
        ch=c.warp(rgb,glob=(sx,sy,0,0,-h))
        fr.append(c.compose(ch,sh_scale=1-0.06*h/8,sh_alpha=1-0.25*h/8))
    return fr
def c8():
    c=Cell(7); c.extract_props([(283,106,299,124)])
    fr=[]
    for t in T:
        b=(1-math.cos(2*math.pi*t))/2
        b=b**1.3
        ch=c.warp(c.rgb,stretch=(7*b,205,0.015*b))
        al=min(1,t/0.2,(1-t)/0.35); al=max(al,0)
        z=(c.props[0],3*math.sin(2*math.pi*t),6-26*t,al,0.9+0.25*t)
        fr.append(c.compose(ch,front=[z]))
    return fr
def c9():
    c=Cell(8); c.extract_props([(250,103,263,126)])
    larm=poly_w([(5,160),(55,160),(66,225),(5,225)],5)
    rarm=poly_w([(246,160),(296,160),(296,206),(250,206)],4)
    fr=[]
    for t in T:
        b=cosb(t,1)
        b=smooth(np.array(b*1.0)).item()
        ch=c.warp(c.rgb,parts=[(larm,(62,195),math.radians(2)*b,0,-4.5*b),(rarm,(248,190),-math.radians(2)*b,0,-4.5*b)],stretch=(-1.5*b,200,0.0))
        q=t
        al=min(1,q/0.12,(1-q)/0.25); al=max(al,0)
        drop=(c.props[0],0,14*q,al,1)
        fr.append(c.compose(ch,front=[drop]))
    return fr

NAMES=['01_happy','02_waving','03_thinking','04_celebrating','05_proud','06_encouraging','07_aha','08_sleepy','09_oops']
FUN=[c1,c2,c3,c4,c5,c6,c7,c8,c9]
if __name__=='__main__':
    sel=[int(a) for a in sys.argv[2:]] or range(1,10)
    for i in sel:
        fr=FUN[i-1]()
        np.save(f'{OUT}/{NAMES[i-1]}.npy',np.stack(fr))
        print(NAMES[i-1],'done', 'loop match:',np.array_equal(fr[0],fr[-1]))
