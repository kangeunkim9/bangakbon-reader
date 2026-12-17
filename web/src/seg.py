# 위·아래 경계 다듬기: 괘선이 있으면 괘선 바로 안쪽, 없으면 먹이 끝나는 곳까지(이미지 5%/95% 제한 없이)
def _runs(idx):
    out=[]
    for y in idx:
        y=int(y)
        if out and y==out[-1][1]+1: out[-1][1]=y
        else: out.append([y,y])
    return out
def vbounds(b, t, bt):
    H_,W=b.shape
    hr=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,W//3),np.uint8)).sum(1)
    R=[r for r in _runs(np.where((b.mean(1)>0.5)|(hr>W//4))[0]) if r[0]>H_*0.01 and r[1]<H_*0.99]  # 스캔 가장자리 띠는 뺀다
    top=[r for r in R if r[1]<H_*0.35 and t-120<r[1]<t+120]
    bot=[r for r in R if r[0]>H_*0.65 and bt-120<r[0]<bt+120]
    if top: t=top[-1][1]+2
    if bot: bt=bot[0][0]-2
    if not top or not bot:
        lines=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((H_//4,1),np.uint8))|cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,W//4),np.uint8))
        sm=np.convolve((b&(1-lines)).mean(1),np.ones(15)/15,'same'); mid=sm[t:bt]
        th=max(0.01,(mid.max() if len(mid) else 0)*0.25)   # 바탕 얼룩까지 따라가지 않게 본문보다 진한 곳만
        if not bot:
            y=bt-12
            while y+1<min(int(H_*0.99),bt+80) and sm[y+1]>th: y+=1
            bt=max(bt,min(H_-1,y+12))
        if not top:
            y=t+12
            while y-1>max(int(H_*0.01),t-80) and sm[y-1]>th: y-=1
            t=min(t,max(0,y-12))
    return t,bt

def segment(im):
    b=binar(im); H_,W=b.shape
    lines=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((H_//4,1),np.uint8))|cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,W//4),np.uint8))
    hr=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((1,W//3),np.uint8)).sum(1); rows=np.where(hr>W//4)[0]; rows=np.array([y for r in _runs(rows) if r[0]>H_*0.01 and r[1]<H_*0.99 for y in range(r[0],r[1]+1)],dtype=int)   # 사진 가장자리 띠 제외
    frame=len(rows)>=2 and rows.max()-rows.min()>H_*0.5
    T,B=(int(rows.min()),int(rows.max())) if frame else (int(H_*0.05),int(H_*0.95))
    bb=b&(1-lines)
    rp=np.convolve(bb[T+5:B-5].mean(1),np.ones(15)/15,'same'); on=np.where(rp>max(0.01,rp.max()*0.08))[0]
    t=max(T+2,T+5+(on.min() if len(on) else 0)-12); bt=min(B-2,T+5+(on.max() if len(on) else B-T-10)+12)
    band=bb[t:bt]; prof=np.convolve(band.mean(0),np.ones(7)/7,'same')
    ink=np.where(prof>0.02)[0]
    if len(ink)==0: return t,bt,[]
    x0,x1=int(ink.min()),int(ink.max())
    p=prof[x0:x1]-prof[x0:x1].mean(); ac=np.correlate(p,p,'full')[len(p)-1:]
    # 2026-11-19: 행 간격을 너비의 1/3까지 찾음(큰 글자·고해상도 사진)
    vals=ac[45:max(150,W//3)]; pk,_=find_peaks(vals); pk=[k for k in pk if vals[k]>0.5*vals.max()] or [int(np.argmax(vals))]
    p0=float(45+pk[0]); best=None
    for pp in np.arange(p0*0.94,p0*1.06,0.5):
        for o in np.arange(0,pp,1.0):
            xs=np.arange(x0-pp+o,x1+pp,pp); xs=xs[(xs>=0)&(xs<W)].astype(int); s=prof[xs].mean()
            if best is None or s<best[0]: best=(s,pp,o)
    _,pp,o=best; xs=np.arange(x0-pp+o,x1+pp,pp); xs=xs[(xs>=0)&(xs<W)]; r=int(pp*0.2)
    xs=[int(max(0,x-r)+np.argmin(prof[max(0,int(x)-r):min(W,int(x)+r+1)])) for x in xs]
    cols=[(a,c) for a,c in zip(xs[:-1],xs[1:]) if c-a>pp*0.5 and band[:,a:c].sum()>200]
    # 맨 가장자리 행: 바깥 경계가 이미지 밖이라 빠지던 것. 먹이 넉넉하면 이미지 끝까지를 한 행으로
    if cols:
        med=float(np.median([band[:,a:c].sum() for a,c in cols]))
        if xs[0]>pp*0.5:
            a=max(0,int(np.floor(xs[0]-pp+0.5)))
            if xs[0]-a>=0.7*pp and band[:,a:xs[0]].sum()>0.3*med: cols.insert(0,(a,xs[0]))
        if W-1-xs[-1]>pp*0.5:
            c=min(W-1,int(np.floor(xs[-1]+pp+0.5)))
            if c-xs[-1]>=0.7*pp and band[:,xs[-1]:c].sum()>0.3*med: cols.append((xs[-1],c))
    if frame: t,bt=T+4,B-4
    t,bt=vbounds(b,t,bt)
    return t,bt,cols[::-1]


# ---------- 필사본용 휜 행 경계 (engine.js의 KP.seams, KP.prepLineCurved와 같은 방식) ----------
def seams(g, t, bt, cols):
    """곧은 경계를 출발점으로, 먹을 덜 지나는 휜 경계(위→아래 단조, 서로 안 겹침)를 동적 계획법으로 찾는다."""
    b=binar(g); Hh,W=b.shape
    lines=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((Hh//4,1),np.uint8))
    ink=cv2.GaussianBlur((b&(1-lines)).astype(np.float64),(0,0),2.5)
    xs=sorted({x for ac in cols for x in ac}); pitch=np.median(np.diff(xs)) if len(xs)>1 else 80
    paths=[]
    for i,x in enumerate(xs):
        lo=int(max(0,x-0.4*pitch, (xs[i-1]+x)/2+1 if i else 0)); hi=int(min(W-1,x+0.4*pitch,(xs[i+1]+x)/2-1 if i+1<len(xs) else W-1))
        C=ink[t:bt,lo:hi+1]; n=C.shape[1]; D=C[0].copy()+0.002*np.abs(np.arange(lo,hi+1)-x); P=np.zeros(C.shape,np.int8)
        for y in range(1,C.shape[0]):
            cand=np.stack([np.r_[np.inf,D[:-1]]+0.03, D, np.r_[D[1:],np.inf]+0.03])
            k=cand.argmin(0); D=cand[k,np.arange(n)]+C[y]; P[y]=k-1
        j=int(D.argmin()); path=np.zeros(C.shape[0],int)
        for y in range(C.shape[0]-1,-1,-1): path[y]=j; j+=P[y,j]
        paths.append(path+lo)
    return xs, paths, b

def crop_curved(g, t, bt, L, R, pad=3):
    """휜 두 경계 사이를 잘라, 행 가운데가 곧게 서도록 줄마다 옮겨 붙인다. 경계 밖은 흰색."""
    a=np.asarray(g); c=(L+R)/2.0; k=max(31,(len(c)//8)|1)
    cs=np.convolve(np.pad(c,(k//2,k//2),mode='edge'),np.ones(k)/k,'valid')
    half=int(np.max(np.maximum(cs-L,R-cs)))+pad; w=2*half+1
    out=np.full((len(c),w),255,np.uint8)
    for y in range(len(c)):
        x0=int(round(cs[y]))-half; l=max(L[y]-pad,0); r=min(R[y]+pad,a.shape[1]-1)
        xa,xb=max(x0,l),min(x0+w-1,r)
        if xb>=xa: out[y,xa-x0:xb-x0+1]=a[t+y,xa:xb+1]
    return Image.fromarray(out)

def clean_boxes(bs, W, H):
    """행 찾기 상자 다듬기: 가로로 누운 상자(로고·쪽번호)와 아주 작은 상자(덧쓴 글자·표시)는 빼고, 같은 행을 두 번 잡은 상자는 합친다."""
    bs=[list(map(int,b)) for b in bs if (b[3]-b[1])>=(b[2]-b[0])]
    if not bs: return []
    mh=float(np.median([b[3]-b[1] for b in bs]))
    bs=drop_spanning([b for b in bs if b[3]-b[1]>=0.15*mh])
    bs.sort(key=lambda b:-(b[3]-b[1]))
    out=[]
    for b in bs:
        for o in out:
            ov=min(b[2],o[2])-max(b[0],o[0]); mw=min(b[2]-b[0],o[2]-o[0])
            yo=min(b[3],o[3])-max(b[1],o[1])
            if ov>0.5*mw and (yo>0.3*(b[3]-b[1]) or -yo<0.02*H):
                o[:]=[min(o[0],b[0]),min(o[1],b[1]),max(o[2],b[2]),max(o[3],b[3])]; break
        else: out.append(b)
    return order_tiers(out)
def drop_spanning(bs):
    """본문 두 행을 각각 잡고 그 둘을 아우르는 넓은 상자를 또 잡은 경우(강릉추월전 1쪽), 넓은 상자를 뺀다(engine.js의 KP.dropSpanning과 같다).
    그냥 두면 합치기에서 한쪽 행을 먹고 다른 쪽은 drop_inner가 협주 줄로 보고 빼서, 두 행이 협주 한 행으로 잘못 읽힌다.
    넓은 상자: 폭이 가운데값의 1.6배 이상. 그 안에 보통 폭(가운데값의 0.7배 이상) 상자 둘이 서로 반 넘게 겹치지 않고
    나란히 들어 있고, 둘이 넓은 상자 폭의 70% 넘게 덮을 때만 뺀다. 협주(보통 폭 행 안의 좁은 두 줄)는 건드리지 않는다."""
    if len(bs)<3: return bs
    mw=float(np.median([b[2]-b[0] for b in bs]))
    def spans(b):
        bw=b[2]-b[0]
        if bw<1.6*mw: return False
        ins=[o for o in bs if o is not b and o[2]-o[0]>=0.7*mw and o[2]-o[0]<bw
             and min(b[2],o[2])-max(b[0],o[0])>=0.7*(o[2]-o[0])
             and min(b[3],o[3])-max(b[1],o[1])>=0.5*min(b[3]-b[1],o[3]-o[1])]
        for i in range(len(ins)):
            for j in range(i+1,len(ins)):
                p,q=ins[i],ins[j]; ov=min(p[2],q[2])-max(p[0],q[0])
                if ov<0.5*min(p[2]-p[0],q[2]-q[0]) and max(p[2],q[2])-min(p[0],q[0])>=0.7*bw: return True
        return False
    return [b for b in bs if not spans(b)]
def order_tiers(bs):
    """행 차례: 보통은 오른쪽 행부터. 위아래 두 단(이상)으로 나뉜 면(목록 면 등)은 위 단을 오른쪽부터 다 읽고 아래 단으로 간다(engine.js의 KP.orderTiers와 같다)."""
    rl=lambda a:sorted(a,key=lambda b:-b[0])
    if len(bs)<6: return rl(bs)
    gs=[]; y1=-1
    for b in sorted(bs,key=lambda b:b[1]):
        if not gs or b[1]>y1: gs.append([]); y1=b[3]
        else: y1=max(y1,b[3])
        gs[-1].append(b)
    if len(gs)<2 or any(len(g)<3 for g in gs): return rl(bs)
    return [b for g in gs for b in rl(g)]
def _fit(ys, xs, w):
    sw=w.sum()
    if sw<=0: return None
    ym=(ys*w).sum()/sw; xm=(xs*w).sum()/sw
    v=((ys-ym)**2*w).sum()
    b=((ys-ym)*(xs-xm)*w).sum()/v if v>0 else 0.0
    return xm, ym, max(-0.25,min(0.25,b))
def crop_skew(g, box):
    """기운 행: 상자 안 먹으로 행 가운데 줄(x = xm + s·(y-ym))을 재고, 그 줄을 따라 같은 폭으로 오려 곧게 세운다.
    거의 곧은 행이면 None(원래대로 상자째 자른다)."""
    a=np.asarray(g,dtype=np.float64); Hh,W=a.shape
    x0,y0,x1,y1=box; bw=x1-x0; h=y1-y0
    if bw<4 or h<4: return None
    sub=a[y0:y1,x0:x1]
    bg=np.percentile(sub,80); lo=np.percentile(sub,3)
    ink=np.clip(bg-sub,0,None); ink[ink<0.3*max(1.0,bg-lo)]=0
    yy,xx=np.nonzero(ink); w=ink[yy,xx]
    f=_fit(yy.astype(np.float64),xx.astype(np.float64),w)
    if f is None: return None
    xm,ym,s=f
    for _ in range(2):   # 옆 행 먹을 덜 보도록 가운데 줄 근처 먹만으로 다시 잰다
        k=np.abs(xx-(xm+s*(yy-ym)))<=0.35*bw
        f=_fit(yy[k].astype(np.float64),xx[k].astype(np.float64),w[k])
        if f is None: break
        xm,ym,s=f
    drift=abs(s)*h
    if drift<0.2*bw: return None
    tw=bw-drift   # 기울기만큼 뺀 실제 행 폭
    d=np.abs(xx-(xm+s*(yy-ym))); k=d<=0.6*bw
    p=float(np.percentile(d[k],95)) if k.any() else tw/2
    hw=int(round(min(bw/2, max(tw/2, p)+3)))
    out=np.full((h,2*hw+1),255,np.uint8)
    for y in range(h):
        c=int(round(x0+xm+s*(y-ym))); l=c-hw
        xa,xb=max(l,0),min(l+2*hw,W-1)
        if xb>=xa: out[y,xa-l:xb-l+1]=a[y0+y,xa:xb+1].astype(np.uint8)
    return out, s, hw

# ---------- 협주(작은 글씨 두 줄) 찾기 (engine.js의 KP.noteSpans·KP.dropInner와 같다) ----------
def _bool_runs(v):
    out=[]; s=None
    for i,x in enumerate(list(v)+[False]):
        if x and s is None: s=i
        if not x and s is not None: out.append((s,i)); s=None
    return out
def note_spans(g, box, w0=None, top=False):
    """행 상자 안에서 가운데가 비고, 양쪽 줄이 다 작은 글자이며, 두 줄이 끊기는 자리가 서로 다른 구간 [(y0,y1,xv)](상자 안 좌표).
    실제로 협주로 읽을지는 판독 확신도로 다시 가린다(갈라 읽은 확신도가 통째로 읽은 것보다 높을 때만)."""
    x0,y0,x1,y1=box; w,h=x1-x0,y1-y0
    if w<10 or h<20: return []
    b=binar(Image.fromarray(np.asarray(g)[y0:y1,x0:x1])).astype(np.uint8); m=int(w*0.05); b[:,:m]=0; b[:,w-m:]=0
    w0=w0 or w; win=max(10,int(w0*(0.8 if top else 1.5))); step=max(2,int(win/8))   # top: 앞 행에서 넘어온 짧은 협주를 행 맨 위에서 찾을 때
    sure=np.zeros(h,int); maybe=np.zeros(h,bool); xsv=np.zeros(h); lo,hi=int(w*0.3),int(w*0.7)
    for s0 in range(0,max(1,h-win+1),step):
        blk=b[s0:s0+win]; p=blk.sum(0).astype(float); tot=p.sum()
        if tot<win*w*0.02: continue
        ps=np.convolve(p,np.ones(5)/5,'same'); xv=lo+int(np.argmin(ps[lo:hi]))
        L=p[:xv].sum(); R=tot-L
        if not (ps[xv]<0.15*ps.max() and min(L,R)>0.2*tot): continue
        rl=blk[:,:xv].sum(1)>1; rr=blk[:,xv:].sum(1)>1
        if rl.mean()<0.3 or rr.mean()<0.3: continue
        maybe[s0:s0+len(blk)]=True; xsv[s0:s0+len(blk)]=xv
        il=[e-s for s,e in _bool_runs(rl)]; ir=[e-s for s,e in _bool_runs(rr)]
        if len(il)<2 or len(ir)<2: continue
        bl,br=~rl,~rr; agree=(bl&br).sum()/max(1,(bl|br).sum())
        if np.median(il+ir)/w0<0.6 and agree<0.12: sure[s0:s0+len(blk)]+=1
    if top: spans=[(s,e,int(np.median(xsv[s:e]))) for s,e in _bool_runs(maybe) if s<0.5*w0 and (sure[s:e]>=1).any() and e-s>=0.4*w0][:1]
    else: spans=[(s,e,int(np.median(xsv[s:e]))) for s,e in _bool_runs(maybe) if (sure[s:e]>=3).any() and e-s>=0.9*w0]
    # 시작 다듬기: 창 단위로 잡아 위쪽 본문 글자 끝이 섞여 들어오기 쉽다. 시작점 근처(-0.5~+0.8 w0)에서
    # 행 전체가 빈 줄이 가장 길게 이어진 곳(본문 글자와 협주 사이의 틈) 끝으로 시작을 옮긴다
    blank=b.sum(1)<=1; sp2=[]
    for s,e,xv in spans:
        c=[(q1-q0,q1) for q0,q1 in _bool_runs(blank) if s-0.5*w0<=q1<=s+0.8*w0 and q1-q0>=3 and q1<e]
        s2=max(c)[1] if c else s
        if e-s2>=(0.4 if top else 0.6)*w0: sp2.append((s2,e,xv))
    spans=sp2
    def one_side(a,c,xv):
        blk=b[a:c]; L,R=blk[:,:max(0,xv-2)].sum(),blk[:,xv+2:].sum(); t=L+R
        return t>0 and min(L,R)<0.15*t
    st=max(2,int(w0*0.3)); out=[]
    for s,e,xv in spans:
        y=e
        while y<h and one_side(y,min(h,y+st),xv): y+=st
        rows=np.nonzero(b[e:min(h,y)].sum(1)>1)[0]; e2=e+int(rows.max())+1 if len(rows) else e
        out.append((s,e2,xv))   # 위쪽으로는 늘리지 않는다
    return out
def note_strip(g, boxA, span, boxB, w0):
    """앞 행(boxA)의 협주가 세 번째 잔글씨 줄로 넘쳐 왼쪽 행 상자(boxB)의 오른쪽 가장자리에 끼어 든 것을 찾는다.
    span=(y0,y1) 앞 행 협주의 위아래(쪽 좌표). 찾으면 그 줄기의 상자 (x0,y0,x1,y1)(쪽 좌표), 없으면 None.
    조건: 그 높이에서 boxB의 먹 줄기가 둘 이상으로 갈리고, 맨 오른쪽 줄기가 협주 한 줄 폭(0.15~0.6 w0)이며,
    그 왼쪽이 넓은 본문 줄기이거나 좁은 줄기 둘(boxB 자신의 협주 두 줄)이고, 세로로 앞 행 협주보다 짧다."""
    ya,yb=span; bx0,bx1=boxB[0],min(boxB[2],boxA[0])
    yt=min(yb,ya+int(4*w0))                       # 세 번째 줄은 협주 맨 위 높이에서 다시 시작한다
    if bx1-bx0<10 or yt-ya<10: return None
    b=binar(Image.fromarray(np.asarray(g)[ya:yt,bx0:bx1])).astype(np.uint8)
    p=np.convolve(b.sum(0).astype(float),np.ones(3)/3,'same'); on=p>0.1*p.max(); gs=[]
    for s,e in _bool_runs(on):
        if gs and s-gs[-1][1]<2: gs[-1]=(gs[-1][0],e)
        else: gs.append((s,e))
    gs=[q for q in gs if q[1]-q[0]>=3]
    if len(gs)<2: return None
    g0,g1=gs[-1]; wd=lambda q:q[1]-q[0]
    if not (0.15*w0<=wd(gs[-1])<=0.6*w0): return None
    prev=gs[:-1]
    if not (wd(prev[-1])>0.6*w0 or (len(prev)>=2 and wd(prev[-1])<=0.6*w0 and wd(prev[-2])<=0.6*w0)): return None
    y0a=max(0,ya-int(w0)); bb=binar(Image.fromarray(np.asarray(g)[y0a:yb,bx0+g0:bx0+g1])).astype(np.uint8)
    rows=bb.sum(1)>1; rs=_bool_runs(rows)
    if not rs: return None
    # 맨 위 먹 덩어리부터 0.5 w0 넘게 비는 데까지를 한 줄기로 본다
    r0,r1=rs[0]
    for a,c in rs[1:]:
        if a-r1>0.5*w0: break
        r1=c
    if r1-r0<0.4*w0 or r1-r0>0.8*(yb-ya): return None
    return (bx0+g0, y0a+r0, bx0+g1, y0a+r1)
def fill_gaps(bs, g):
    """필사본 행 찾기 모델이 놓친 행을 메운다(engine.js의 KP.fillGaps와 같다). g: 면 흑백 배열(numpy uint8, 높이×폭).
    찾은 행의 폭 가운데값 W·행 사이 pitch를 재고, 이웃 상자 사이가 행 하나 넘게 벌어진 곳과 맨 바깥 상자 바깥 행 자리(양쪽 2개까지)에
    먹이 본문 행처럼 세로로 이어져 있으면 상자를 더한다. 단이 여럿인 면은 건드리지 않는다."""
    if len(bs)<3: return bs
    H,Wg=g.shape
    rl=sorted(bs,key=lambda b:-b[0])
    if order_tiers(bs)!=rl and len(bs)>=6: return bs
    bs=rl; W=float(np.median([b[2]-b[0] for b in bs])); cs=[(b[0]+b[2])/2 for b in bs]
    ds=[cs[i]-cs[i+1] for i in range(len(cs)-1) if cs[i]-cs[i+1]>0]
    pitch=float(np.median(ds)) if ds else 0.0
    if not pitch>0.8*W: pitch=max(pitch,1.1*W)
    top=int(round(np.median([b[1] for b in bs]))); bot=int(round(np.median([b[3] for b in bs])))
    if bot-top<3*W: return bs
    px=np.concatenate([g[max(0,b[1]):min(H,b[3]):7, max(0,b[0]):min(Wg,b[2]):3].ravel() for b in bs])
    if not px.size: return bs
    lo,hi=np.percentile(px,10),np.percentile(px,90)
    if hi-lo<40: return bs
    thr=(lo+hi)/2
    def stat(x0,x1):
        x0=max(0,int(round(x0))); x1=min(Wg,int(round(x1))); w=x1-x0
        if w<0.6*W: return None
        a=g[max(0,top):min(H,bot):2, x0:x1]<thr
        if not a.size: return None
        c=a.sum(1); tot=c.sum(); colc=np.sort(a.sum(0))[::-1]; k=max(1,int(round(0.15*w)))
        return dict(frac=float((c>0.08*w).mean()), mean=float(tot/max(1,a.size)), conc=float(colc[:k].sum()/tot) if tot else 1.0)
    ref=[r for r in (stat(b[0],b[2]) for b in bs) if r]
    if not ref: return bs
    rf=float(np.median([r['frac'] for r in ref])); rm=float(np.median([r['mean'] for r in ref]))
    cands=[]
    for i in range(len(bs)-1):
        span=cs[i]-cs[i+1]; k=int(round(span/pitch))-1
        for j in range(1,k+1): cands.append(cs[i]-j*span/(k+1))
    for j in (1,2): cands+=[cs[-1]-j*pitch, cs[0]+j*pitch]
    out=list(bs)
    for c in cands:
        x0,x1=c-W/2,c+W/2
        if x0<0 or x1>Wg: continue
        if any(min(b[2],x1)-max(b[0],x0)>0.3*W for b in out): continue
        st=stat(x0,x1)
        if st and st['frac']>=max(0.3,0.5*rf) and 0.5*rm<=st['mean']<=2*rm and st['conc']<0.6:
            out.append([int(round(x0)),top,int(round(x1)),bot])
    return sorted(out,key=lambda b:-b[0]) if len(out)>len(bs) else bs
def drop_inner(bs):
    """다른 상자 안에 대부분(60% 넘게) 들어가는 좁은 상자(협주 한 줄을 따로 잡은 것)는 뺀다."""
    area=lambda b:max(1,(b[2]-b[0])*(b[3]-b[1]))
    def inside(b,o): return area(o)>area(b) and (o[2]-o[0])>(b[2]-b[0]) and max(0,min(b[2],o[2])-max(b[0],o[0]))*max(0,min(b[3],o[3])-max(b[1],o[1]))>0.6*area(b)
    return [b for i,b in enumerate(bs) if not any(j!=i and inside(b,o) for j,o in enumerate(bs))]
