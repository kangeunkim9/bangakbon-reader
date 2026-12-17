// 한글 고소설 자동 판독기 엔진: Colab 판독 노트북(②·③)의 행 자르기·전처리·디코딩을 그대로 옮긴 것
(function(){
const KP = {};
const H = 64, MAXW = 1600;

// ---------- 그림 ----------
// gray = {w, h, d: Uint8Array}
KP.grayFromImageData = function(id){
  const n = id.width*id.height, s = id.data, d = new Uint8Array(n);
  for (let i=0,j=0;i<n;i++,j+=4) d[i] = (s[j]*19595 + s[j+1]*38470 + s[j+2]*7471 + 0x8000) >> 16; // PIL convert('L')
  return {w:id.width, h:id.height, d};
};
KP.grayFromCanvasSource = function(src, w, h){
  const c = document.createElement('canvas'); c.width=w; c.height=h;
  const g = c.getContext('2d', {willReadFrequently:true}); g.drawImage(src,0,0,w,h);
  return KP.grayFromImageData(g.getImageData(0,0,w,h));
};

// cv2.adaptiveThreshold(MEAN_C, BINARY_INV, 51, 12) → 먹=1
function binar(im){
  const {w,h,d} = im, r = 25, k = 51;
  const hs = new Int32Array(w*h);
  for (let y=0;y<h;y++){
    const row = y*w; let s = 0;
    for (let i=-r;i<=r;i++) s += d[row + Math.min(w-1, Math.max(0,i))];
    for (let x=0;x<w;x++){
      hs[row+x] = s;
      s += d[row + Math.min(w-1, x+r+1)] - d[row + Math.max(0, x-r)];
    }
  }
  const b = new Uint8Array(w*h), area = k*k;
  for (let x=0;x<w;x++){
    let s = 0;
    for (let i=-r;i<=r;i++) s += hs[Math.min(h-1, Math.max(0,i))*w + x];
    for (let y=0;y<h;y++){
      const m = Math.round(s/area);
      b[y*w+x] = (d[y*w+x] - m <= -12) ? 1 : 0;
      s += hs[Math.min(h-1, y+r+1)*w + x] - hs[Math.max(0, y-r)*w + x];
    }
  }
  return b;
}
// 선 모양 구조 요소로 열기(open). 침식은 바깥=1, 팽창은 바깥=0 (OpenCV 기본값)
function open1d(src, w, h, k, vertical){
  const a = Math.floor(k/2), out = new Uint8Array(w*h);
  const n = vertical ? h : w, m = vertical ? w : h;
  const ero = new Uint8Array(n), zp = new Int32Array(n+1);
  for (let j=0;j<m;j++){
    const at = vertical ? (i)=>i*w+j : (i)=>j*w+i;
    zp[0]=0; for (let i=0;i<n;i++) zp[i+1] = zp[i] + (src[at(i)] ? 0 : 1);
    for (let i=0;i<n;i++){
      const lo = Math.max(0, i-a), hi = Math.min(n-1, i-a+k-1);
      ero[i] = (zp[hi+1]-zp[lo]) === 0 ? 1 : 0;
    }
    // 팽창: 같은 창에서 하나라도 1
    let op = new Int32Array(n+1);
    for (let i=0;i<n;i++) op[i+1] = op[i] + ero[i];
    for (let i=0;i<n;i++){
      const lo = Math.max(0, i-a), hi = Math.min(n-1, i-a+k-1);
      if (hi>=lo && op[hi+1]-op[lo] > 0) out[at(i)] = 1;
    }
  }
  return out;
}
function convSame(x, k){ // np.convolve(x, ones(k)/k, 'same'), k 홀수
  const n = x.length, r = (k-1)>>1, out = new Float64Array(n);
  for (let i=0;i<n;i++){ let s=0; for (let j=i-r;j<=i+r;j++) if (j>=0 && j<n) s += x[j]; out[i] = s/k; }
  return out;
}
function arange(start, stop, step){ const n = Math.max(0, Math.ceil((stop-start)/step)), a = new Array(n); for (let i=0;i<n;i++) a[i]=start+i*step; return a; }
function findPeaks(x){ // scipy.signal.find_peaks (조건 없음)
  const pk=[]; let i=1; const n=x.length;
  while (i<n-1){
    if (x[i-1] < x[i]){
      let ia=i+1; while (ia<n-1 && x[ia]===x[i]) ia++;
      if (x[ia] < x[i]){ pk.push((i + ia - 1) >> 1); i = ia; }
    }
    i++;
  }
  return pk;
}

// 위·아래 경계 다듬기: 괘선이 있으면 괘선 바로 안쪽, 없으면 먹이 끝나는 곳까지 (이미지 5%/95%에서 자르지 않음)
function vbounds(b, bb, h3, W, Hh, t, bt){
  const R=[]; 
  for (let y=0;y<Hh;y++){
    let sb=0, sh=0; for (let x=0;x<W;x++){ sb+=b[y*W+x]; sh+=h3[y*W+x]; }
    if (sb/W>0.5 || sh>Math.floor(W/4)){ if (R.length && y===R[R.length-1][1]+1) R[R.length-1][1]=y; else R.push([y,y]); }
  }
  const RR=R.filter(r=>r[0]>Hh*0.01 && r[1]<Hh*0.99);
  const top=RR.filter(r=>r[1]<Hh*0.35 && r[1]>t-120 && r[1]<t+120), bot=RR.filter(r=>r[0]>Hh*0.65 && r[0]>bt-120 && r[0]<bt+120);
  if (top.length) t=top[top.length-1][1]+2;
  if (bot.length) bt=bot[0][0]-2;
  if (!top.length || !bot.length){
    const rm=new Float64Array(Hh); for (let y=0;y<Hh;y++){ let s=0; for (let x=0;x<W;x++) s+=bb[y*W+x]; rm[y]=s/W; }
    const sm=convSame(Array.from(rm),15); let mx=0; for (let y=t;y<bt;y++) mx=Math.max(mx,sm[y]);
    const th=Math.max(0.01,mx*0.25);
    if (!bot.length){ let y=bt-12; while (y+1<Math.min(Math.trunc(Hh*0.99),bt+80) && sm[y+1]>th) y++; bt=Math.max(bt,Math.min(Hh-1,y+12)); }
    if (!top.length){ let y=t+12; while (y-1>Math.max(Math.trunc(Hh*0.01),t-80) && sm[y-1]>th) y--; t=Math.min(t,Math.max(0,y-12)); }
  }
  return [t, bt];
}

// segment(): 위·아래 경계와 행(세로줄) 목록. 오른쪽 행부터.
KP.segment = function(im){
  const {w:W, h:Hh} = im; const b = binar(im);
  const vl = open1d(b, W, Hh, Math.floor(Hh/4), true), hl = open1d(b, W, Hh, Math.floor(W/4), false);
  const bb = new Uint8Array(W*Hh); for (let i=0;i<bb.length;i++) bb[i] = b[i] & (1 - (vl[i]|hl[i]));
  const h3 = open1d(b, W, Hh, Math.floor(W/3), false);
  const rows=[]; for (let y=0;y<Hh;y++){ let s=0; for (let x=0;x<W;x++) s+=h3[y*W+x]; if (s > Math.floor(W/4)) rows.push(y); }
  { // 사진 가장자리에 닿은 띠(종이 끝, 스캔 테두리)는 판 테두리로 보지 않는다
    const keep=[]; let i=0;
    while (i<rows.length){ let j=i; while (j+1<rows.length && rows[j+1]===rows[j]+1) j++;
      if (rows[i]>Hh*0.01 && rows[j]<Hh*0.99) for (let k=i;k<=j;k++) keep.push(rows[k]);
      i=j+1; }
    rows.length=0; rows.push(...keep); }
  const frame = rows.length>=2 && rows[rows.length-1]-rows[0] > Hh*0.5;
  let T, B; if (frame){ T=rows[0]; B=rows[rows.length-1]; } else { T=Math.trunc(Hh*0.05); B=Math.trunc(Hh*0.95); }
  const rm = []; for (let y=T+5;y<B-5;y++){ let s=0; for (let x=0;x<W;x++) s+=bb[y*W+x]; rm.push(s/W); }
  const rp = convSame(rm, 15); let mx=-Infinity; for (const v of rp) mx=Math.max(mx,v);
  const th = Math.max(0.01, mx*0.08); const on=[]; rp.forEach((v,i)=>{ if (v>th) on.push(i); });
  let t = Math.max(T+2, T+5+(on.length?on[0]:0)-12), bt = Math.min(B-2, T+5+(on.length?on[on.length-1]:B-T-10)+12);
  const colsum = new Float64Array(W);
  for (let y=t;y<bt;y++) for (let x=0;x<W;x++) colsum[x]+=bb[y*W+x];
  const prof = convSame(Array.from(colsum, v=>v/(bt-t)), 7);
  const ink=[]; for (let x=0;x<W;x++) if (prof[x]>0.02) ink.push(x);
  if (!ink.length) return {t, bt, cols:[]};
  const x0=ink[0], x1=ink[ink.length-1];
  let mean=0; for (let i=x0;i<x1;i++) mean+=prof[i]; mean/=(x1-x0);
  const p=[]; for (let i=x0;i<x1;i++) p.push(prof[i]-mean);
  // 행 간격은 45px부터 이미지 너비의 1/3까지 찾는다(완판처럼 글자가 큰 판본, 해상도가 높은 사진)
  const LMAX=Math.max(150, Math.floor(W/3));
  const vals=[]; for (let lag=45; lag<LMAX && lag<p.length; lag++){ let s=0; for (let i=0;i+lag<p.length;i++) s+=p[i]*p[i+lag]; vals.push(s); }
  if (!vals.length) return {t, bt, cols:[]};
  let vmax=-Infinity, vam=0; vals.forEach((v,i)=>{ if (v>vmax){ vmax=v; vam=i; } });
  let pk = findPeaks(vals).filter(k=>vals[k]>0.5*vmax); if (!pk.length) pk=[vam];
  const p0 = 45+pk[0]; let best=null;
  for (const pp of arange(p0*0.94, p0*1.06, 0.5)){
    for (const o of arange(0, pp, 1.0)){
      const xs = arange(x0-pp+o, x1+pp, pp).filter(x=>x>=0 && x<W).map(x=>Math.trunc(x));
      let s=0; for (const x of xs) s+=prof[x]; s/=xs.length;
      if (best===null || s<best[0]) best=[s,pp,o];
    }
  }
  const pp=best[1], o=best[2], r=Math.trunc(pp*0.2);
  const xs = arange(x0-pp+o, x1+pp, pp).filter(x=>x>=0 && x<W).map(x=>{
    const lo=Math.max(0,Math.trunc(x)-r), hi=Math.min(W,Math.trunc(x)+r+1);
    let am=lo; for (let i=lo;i<hi;i++) if (prof[i]<prof[am]) am=i;
    return Math.trunc(Math.max(0,x-r)) + (am-lo);
  });
  const cols=[];
  for (let i=0;i+1<xs.length;i++){
    const a=xs[i], c=xs[i+1]; if (!(c-a > pp*0.5)) continue;
    let s=0; for (let x=a;x<c;x++) s+=colsum[x]; if (s>200) cols.push([a,c]);
  }
  // 맨 가장자리 행: 바깥 경계가 이미지 밖이라 빠지던 것. 먹이 넉넉하면 이미지 끝까지를 한 행으로
  let addL=false, addR=false;
  if (cols.length){
    const sum=(a,c)=>{ let s=0; for (let x=a;x<c;x++) s+=colsum[x]; return s; };
    const ss=cols.map(([a,c])=>sum(a,c)).sort((u,v)=>u-v), med=ss.length%2?ss[(ss.length-1)/2]:(ss[ss.length/2-1]+ss[ss.length/2])/2;
    if (xs[0]>pp*0.5){ const a=Math.max(0,Math.round(xs[0]-pp)); if (xs[0]-a>=0.7*pp && sum(a,xs[0])>0.3*med){ cols.unshift([a,xs[0]]); addL=true; } }
    const L=xs[xs.length-1]; if (W-1-L>pp*0.5){ const c=Math.min(W-1,Math.round(L+pp)); if (c-L>=0.7*pp && sum(L,c)>0.3*med){ cols.push([L,c]); addR=true; } }
  }
  if (frame){ t=T+4; bt=B-4; }
  [t, bt] = vbounds(b, bb, h3, W, Hh, t, bt);
  return {t, bt, cols: cols.reverse(), pitch: pp, edge:{first:addR, last:addL}};   // 뒤집었으므로 오른쪽 끝이 첫 행
};

// ---------- 필사본용 휜 행 경계 ----------
// seams(): segment()가 찾은 곧은 경계를 출발점으로, 먹을 덜 지나는 휜 경계(위→아래, 한 칸씩만 옆으로)를
// 동적 계획법으로 찾는다. 결과는 경계 x마다 [t, bt) 각 줄의 x 위치. Python seg.py의 seams()와 같다.
KP.seams = function(im, seg){
  const {w:W, h:Hh} = im, t=seg.t, bt=seg.bt, Hb=bt-t; if (Hb<2) return {};
  const b = binar(im), vl = open1d(b, W, Hh, Math.floor(Hh/4), true);
  // 세로 줄(광곽·계선)을 뺀 먹을 가우스(σ 2.5)로 흐리게
  const R=8, ker=[]; let ks=0; for (let i=-R;i<=R;i++){ const v=Math.exp(-i*i/(2*2.5*2.5)); ker.push(v); ks+=v; } for (let i=0;i<ker.length;i++) ker[i]/=ks;
  const raw=new Float32Array(W*Hb); for (let y=0;y<Hb;y++) for (let x=0;x<W;x++){ const i=(t+y)*W+x; raw[y*W+x]=b[i]&(1-vl[i]); }
  const tmp=new Float32Array(W*Hb), ink=new Float32Array(W*Hb);
  for (let y=0;y<Hb;y++) for (let x=0;x<W;x++){ let s=0; for (let k=-R;k<=R;k++){ let xx=x+k; xx=xx<0?-xx-1:xx>=W?2*W-xx-1:xx; xx=Math.min(W-1,Math.max(0,xx)); s+=raw[y*W+xx]*ker[k+R]; } tmp[y*W+x]=s; }
  for (let y=0;y<Hb;y++) for (let x=0;x<W;x++){ let s=0; for (let k=-R;k<=R;k++){ let yy=y+k; yy=yy<0?-yy-1:yy>=Hb?2*Hb-yy-1:yy; yy=Math.min(Hb-1,Math.max(0,yy)); s+=tmp[yy*W+x]*ker[k+R]; } ink[y*W+x]=s; }
  const xs=[...new Set(seg.cols.flat())].sort((a,c)=>a-c);
  const pitch = seg.pitch || 80, paths={};
  xs.forEach((x,i)=>{
    const lo=Math.trunc(Math.max(0, x-0.4*pitch, i?(xs[i-1]+x)/2+1:0)), hi=Math.trunc(Math.min(W-1, x+0.4*pitch, i+1<xs.length?(xs[i+1]+x)/2-1:W-1));
    const n=hi-lo+1; if (n<1){ paths[x]=new Int32Array(Hb).fill(x); return; }
    let D=new Float64Array(n); for (let j=0;j<n;j++) D[j]=ink[lo+j]+0.002*Math.abs(lo+j-x);
    const P=new Int8Array(Hb*n);
    for (let y=1;y<Hb;y++){
      const N=new Float64Array(n);
      for (let j=0;j<n;j++){
        let best=D[j], k=0;
        if (j>0 && D[j-1]+0.03<best){ best=D[j-1]+0.03; k=-1; }
        if (j+1<n && D[j+1]+0.03<best){ best=D[j+1]+0.03; k=1; }
        N[j]=best+ink[y*W+lo+j]; P[y*n+j]=k;
      }
      D=N;
    }
    let j=0; for (let k=1;k<n;k++) if (D[k]<D[j]) j=k;
    const path=new Int32Array(Hb);
    for (let y=Hb-1;y>=0;y--){ path[y]=j+lo; j+=P[y*n+j]; }
    paths[x]=path;
  });
  return paths;
};
// 휜 두 경계 사이를 잘라, 행 가운데가 곧게 서도록 줄마다 옮겨 붙인 뒤(경계 밖은 흰색) 판독용으로 만든다
KP.prepLineCurved = function(im, L, R, t, bt){
  const Hb=L.length, pad=3, c=new Float64Array(Hb); for (let y=0;y<Hb;y++) c[y]=(L[y]+R[y])/2;
  const k=Math.max(31, Math.trunc(Hb/8)|1), h2=k>>1, cs=new Float64Array(Hb);
  for (let y=0;y<Hb;y++){ let s=0; for (let i=y-h2;i<=y+h2;i++) s+=c[Math.min(Hb-1,Math.max(0,i))]; cs[y]=s/k; }
  let half=0; for (let y=0;y<Hb;y++) half=Math.max(half, cs[y]-L[y], R[y]-cs[y]); half=Math.trunc(half)+pad;
  const w=2*half+1, out=new Uint8Array(w*Hb).fill(255);
  for (let y=0;y<Hb;y++){
    const x0=Math.round(cs[y])-half, l=Math.max(L[y]-pad,0), r=Math.min(R[y]+pad,im.w-1), xa=Math.max(x0,l), xb=Math.min(x0+w-1,r);
    for (let x=xa;x<=xb;x++) out[y*w+x-x0]=im.d[(t+y)*im.w+x];
  }
  let rr = cropRot({w, h:Hb, d:out}, 0, 0, w, Hb);
  return toInput(autocontrast(rr));
};

// ---------- 필사본: 행 찾기 상자 다듬기와 기운 행 오리기 (seg.py의 clean_boxes·crop_skew와 같다) ----------
// cleanBoxes(): 가로로 누운 상자(로고·쪽번호)와 아주 작은 상자(행 사이에 덧쓴 글자·표시)는 빼고,
// 같은 행을 두 번 잡은 상자는 하나로 합친다. 상자는 [x0,y0,x1,y1], 결과는 오른쪽 행부터.
KP.cleanBoxes = function(bs, W, H){
  bs = bs.filter(b=>(b[3]-b[1])>=(b[2]-b[0])).map(b=>b.map(v=>Math.trunc(v)));
  if (!bs.length) return [];
  const hs = bs.map(b=>b[3]-b[1]).sort((a,c)=>a-c), n=hs.length, mh = n%2 ? hs[(n-1)/2] : (hs[n/2-1]+hs[n/2])/2;
  bs = KP.dropSpanning(bs.filter(b=>b[3]-b[1] >= 0.15*mh)).sort((p,q)=>(q[3]-q[1])-(p[3]-p[1]));
  const out=[];
  for (const b of bs){
    let merged=false;
    for (const o of out){
      const ov=Math.min(b[2],o[2])-Math.max(b[0],o[0]), mw=Math.min(b[2]-b[0],o[2]-o[0]), yo=Math.min(b[3],o[3])-Math.max(b[1],o[1]);
      if (ov>0.5*mw && (yo>0.3*(b[3]-b[1]) || -yo<0.02*H)){ o[0]=Math.min(o[0],b[0]); o[1]=Math.min(o[1],b[1]); o[2]=Math.max(o[2],b[2]); o[3]=Math.max(o[3],b[3]); merged=true; break; }
    }
    if (!merged) out.push(b.slice());
  }
  return KP.orderTiers(out);
};
// dropSpanning(): 본문 두 행을 각각 잡고 그 둘을 아우르는 넓은 상자를 또 잡은 경우(강릉추월전 1쪽), 넓은 상자를 뺀다.
// 그냥 두면 합치기에서 한쪽 행을 먹고 다른 쪽은 dropInner가 협주 줄로 보고 빼서, 두 행이 협주 한 행으로 잘못 읽힌다.
// 넓은 상자: 폭이 가운데값의 1.6배 이상. 그 안에 보통 폭(가운데값의 0.7배 이상) 상자 둘이 서로 반 넘게 겹치지 않고
// 나란히 들어 있고, 둘이 넓은 상자 폭의 70% 넘게 덮을 때만 뺀다. 협주(보통 폭 행 안의 좁은 두 줄)는 건드리지 않는다.
KP.dropSpanning = function(bs){
  if (bs.length<3) return bs;
  const ws=bs.map(b=>b[2]-b[0]).sort((a,c)=>a-c), n=ws.length, mw = n%2 ? ws[(n-1)/2] : (ws[n/2-1]+ws[n/2])/2;
  const spans=b=>{
    const bw=b[2]-b[0]; if (bw<1.6*mw) return false;
    const ins=bs.filter(o=>o!==b && (o[2]-o[0])>=0.7*mw && (o[2]-o[0])<bw &&
      Math.min(b[2],o[2])-Math.max(b[0],o[0]) >= 0.7*(o[2]-o[0]) &&
      Math.min(b[3],o[3])-Math.max(b[1],o[1]) >= 0.5*Math.min(b[3]-b[1],o[3]-o[1]));
    for (let i=0;i<ins.length;i++) for (let j=i+1;j<ins.length;j++){
      const p=ins[i], q=ins[j], ov=Math.min(p[2],q[2])-Math.max(p[0],q[0]);
      if (ov<0.5*Math.min(p[2]-p[0],q[2]-q[0]) && Math.max(p[2],q[2])-Math.min(p[0],q[0]) >= 0.7*bw) return true;
    }
    return false;
  };
  return bs.filter(b=>!spans(b));
};
// 행 차례: 보통은 오른쪽 행부터. 목록 면처럼 위아래 두 단(이상)으로 나뉜 면은 위 단을 오른쪽부터 다 읽고 아래 단으로 간다.
// 단은 세로로 겹치는 상자끼리 묶어 찾고(어느 상자도 걸치지 않는 가로 틈이 있으면 단이 나뉨), 단마다 행이 3개 이상일 때만 단으로 본다.
KP.orderTiers = function(bs){
  const rl=a=>a.slice().sort((p,q)=>q[0]-p[0]);
  if (bs.length<6) return rl(bs);
  const by=bs.slice().sort((p,q)=>p[1]-q[1]), gs=[]; let g=null, y1=-1;
  for (const b of by){ if (!g || b[1]>y1){ g=[]; gs.push(g); y1=b[3]; } else y1=Math.max(y1,b[3]); g.push(b); }
  if (gs.length<2 || gs.some(g=>g.length<3)) return rl(bs);
  const r=gs.flatMap(rl); r.tiers=gs.length; return r;   // 단 수를 붙여 둔다(목록 면 띄어쓰기에 씀)
};
function pctl(arr, q){ // numpy percentile(linear)
  const a=Float64Array.from(arr).sort(), n=a.length; if (!n) return 0;
  const pos=(n-1)*q/100, i=Math.floor(pos), f=pos-i; return i+1<n ? a[i]+(a[i+1]-a[i])*f : a[i];
}
function wfit(ys, xs, w, keep){
  let sw=0, sy=0, sx=0; for (let i=0;i<w.length;i++) if (!keep||keep[i]){ sw+=w[i]; sy+=ys[i]*w[i]; sx+=xs[i]*w[i]; }
  if (sw<=0) return null; const ym=sy/sw, xm=sx/sw; let v=0, c=0;
  for (let i=0;i<w.length;i++) if (!keep||keep[i]){ const dy=ys[i]-ym; v+=dy*dy*w[i]; c+=dy*(xs[i]-xm)*w[i]; }
  const b = v>0 ? c/v : 0; return [xm, ym, Math.max(-0.25, Math.min(0.25, b))];
}
// prepLineSkew(): 상자 안 먹으로 행 가운데 줄(x = xm + s·(y−ym))을 재고, 그 줄을 따라 같은 폭으로 오려 곧게 세운다.
// 거의 곧은 행이면 null(원래대로 상자째 자른다).
KP.skewStrip = function(im, box){
  const [x0,y0,x1,y1]=box, bw=x1-x0, h=y1-y0; if (bw<4 || h<4) return null;
  const sub=new Float64Array(bw*h); for (let y=0;y<h;y++) for (let x=0;x<bw;x++) sub[y*bw+x]=im.d[(y0+y)*im.w+x0+x];
  const bg=pctl(sub,80), lo=pctl(sub,3), thr=0.3*Math.max(1, bg-lo);
  const ys=[], xs=[], w=[];
  for (let y=0;y<h;y++) for (let x=0;x<bw;x++){ const v=bg-sub[y*bw+x]; if (v>0 && v>=thr){ ys.push(y); xs.push(x); w.push(v); } }
  let f=wfit(ys,xs,w,null); if (!f) return null;
  for (let it=0; it<2; it++){
    const keep=xs.map((x,i)=>Math.abs(x-(f[0]+f[2]*(ys[i]-f[1])))<=0.35*bw);
    const g=wfit(ys,xs,w,keep); if (!g) break; f=g;
  }
  const [xm,ym,s]=f, drift=Math.abs(s)*h; if (drift<0.2*bw) return null;
  const tw=bw-drift, d=[]; for (let i=0;i<xs.length;i++){ const v=Math.abs(xs[i]-(xm+s*(ys[i]-ym))); if (v<=0.6*bw) d.push(v); }
  const p = d.length ? pctl(d,95) : tw/2, hw=Math.round(Math.min(bw/2, Math.max(tw/2, p)+3)), ww=2*hw+1;
  const out=new Uint8Array(ww*h).fill(255);
  for (let y=0;y<h;y++){
    const c=Math.round(x0+xm+s*(y-ym)), l=c-hw, xa=Math.max(l,0), xb=Math.min(l+2*hw, im.w-1);
    for (let x=xa;x<=xb;x++) out[y*ww+x-l]=im.d[(y0+y)*im.w+x];
  }
  return {w:ww, h, d:out, slope:s};
};
KP.prepLineBox = function(im, box){
  const st=KP.skewStrip(im, box);
  if (!st) return KP.prepLine(im, box[0], box[2], box[1], box[3]);
  return toInput(autocontrast(cropRot(st, 0, 0, st.w, st.h)));
};

// 한 행 잘라 90도 돌리고 autocontrast(1%) → 높이 64로 줄이기 (PIL 방식 그대로)
function cropRot(im, x0, y0, x1, y1){ // PIL crop: 바깥은 0
  const w0=x1-x0, h0=y1-y0, out=new Uint8Array(w0*h0); // 돌린 그림: 너비 h0, 높이 w0
  for (let yp=0; yp<w0; yp++){
    const xs = x0 + (w0-1-yp);
    for (let xp=0; xp<h0; xp++){
      const ys = y0 + xp;
      out[yp*h0+xp] = (xs>=0 && xs<im.w && ys>=0 && ys<im.h) ? im.d[ys*im.w+xs] : 0;
    }
  }
  return {w:h0, h:w0, d:out};
}
function autocontrast(im){
  const h=new Array(256).fill(0); for (const v of im.d) h[v]++;
  const n=im.d.length; let cut=Math.floor(n*1/100);
  for (let lo=0;lo<256;lo++){ if (cut>h[lo]){ cut-=h[lo]; h[lo]=0; } else { h[lo]-=cut; cut=0; } if (cut<=0) break; }
  cut=Math.floor(n*1/100);
  for (let hi=255;hi>=0;hi--){ if (cut>h[hi]){ cut-=h[hi]; h[hi]=0; } else { h[hi]-=cut; cut=0; } if (cut<=0) break; }
  let lo=0; for (;lo<256;lo++) if (h[lo]) break;
  let hi=255; for (;hi>=0;hi--) if (h[hi]) break;
  const lut=new Uint8Array(256);
  if (hi<=lo) for (let i=0;i<256;i++) lut[i]=i;
  else { const sc=255/(hi-lo), off=-lo*sc; for (let i=0;i<256;i++){ let v=Math.trunc(i*sc+off); lut[i]=v<0?0:v>255?255:v; } }
  const d=new Uint8Array(n); for (let i=0;i<n;i++) d[i]=lut[im.d[i]];
  return {w:im.w, h:im.h, d};
}
function coeffs(inSize, outSize){
  const scale=inSize/outSize, fs=Math.max(scale,1), support=fs, ss=1/fs, list=[];
  for (let xx=0;xx<outSize;xx++){
    const center=(xx+0.5)*scale;
    let xmin=Math.trunc(center-support+0.5); if (xmin<0) xmin=0;
    let xmax=Math.trunc(center+support+0.5); if (xmax>inSize) xmax=inSize; xmax-=xmin;
    const k=[]; let ww=0;
    for (let x=0;x<xmax;x++){ let t=Math.abs((x+xmin-center+0.5)*ss); const v=t<1?1-t:0; k.push(v); ww+=v; }
    const ki=k.map(v=>{ v = ww!==0 ? v/ww : v; const f=v*(1<<22); return f<0 ? Math.trunc(-0.5+f) : Math.trunc(0.5+f); });
    list.push([xmin, ki]);
  }
  return list;
}
function resizeBilinear(im, ow, oh){ // Pillow ImagingResample, 8비트: 가로 → 세로
  let cur=im;
  if (ow!==im.w){
    const cf=coeffs(im.w, ow), d=new Uint8Array(ow*im.h);
    for (let y=0;y<im.h;y++) for (let x=0;x<ow;x++){
      const [xm,k]=cf[x]; let s=1<<21; for (let i=0;i<k.length;i++) s+=im.d[y*im.w+xm+i]*k[i];
      let v=Math.floor(s/4194304); d[y*ow+x]=v<0?0:v>255?255:v;
    }
    cur={w:ow,h:im.h,d};
  }
  if (oh!==cur.h){
    const cf=coeffs(cur.h, oh), d=new Uint8Array(ow*oh);
    for (let y=0;y<oh;y++){ const [ym,k]=cf[y];
      for (let x=0;x<ow;x++){ let s=1<<21; for (let i=0;i<k.length;i++) s+=cur.d[(ym+i)*ow+x]*k[i];
        let v=Math.floor(s/4194304); d[y*ow+x]=v<0?0:v>255?255:v; } }
    cur={w:ow,h:oh,d};
  }
  return cur;
}
KP.prepLine = function(im, a, c, t, bt){
  let r = cropRot(im, Math.max(0,a-3), t, c+3, bt);
  return toInput(autocontrast(r));
};
// 판독 모델마다 받는 행 그림 꼴이 다르다.
//  crnn(10차까지): 높이 64, 1채널, 먹=1 바탕=0, 너비 그대로(최대 1600)
//  svtr(SVTRv2): 높이 48, 3채널, -1~1(바탕=+1), 너비 최대 1280을 32의 배수로 채움(흰 바탕)
KP.FMT = 'crnn';
function toInput(r){
  if (KP.FMT==='svtr'){
    const SH=48, nw=Math.min(1280, Math.max(64, Math.trunc(r.w*SH/r.h)));
    const z=resizeBilinear(r, nw, SH), W=Math.ceil(nw/32)*32, f=new Float32Array(3*SH*W).fill(1);
    for (let y=0;y<SH;y++) for (let x=0;x<nw;x++){ const v=z.d[y*nw+x]/127.5-1; f[y*W+x]=v; f[SH*W+y*W+x]=v; f[2*SH*W+y*W+x]=v; }
    return {data:f, w:W, shape:[1,3,SH,W]};
  }
  const nw = Math.min(MAXW, Math.max(32, Math.trunc(r.w*H/r.h)));
  const z = resizeBilinear(r, nw, H);
  const f = new Float32Array(nw*H); for (let i=0;i<f.length;i++) f[i]=1-z.d[i]/255;
  return {data:f, w:nw, shape:[1,1,H,nw]};
}

// ---------- 디코딩 ----------
KP.logSoftmax = function(y, T, C){
  const out = new Float32Array(T*C);
  for (let t=0;t<T;t++){ let m=-Infinity; for (let c=0;c<C;c++) m=Math.max(m,y[t*C+c]);
    let s=0; for (let c=0;c<C;c++) s+=Math.exp(y[t*C+c]-m); const l=m+Math.log(s);
    for (let c=0;c<C;c++) out[t*C+c]=y[t*C+c]-l; }
  return out;
};
KP.greedy = function(lp, T, C, chars){
  let prev=0, o='';
  for (let t=0;t<T;t++){ let k=0, m=-Infinity; for (let c=0;c<C;c++) if (lp[t*C+c]>m){ m=lp[t*C+c]; k=c; }
    if (k!==prev && k!==0) o+=chars[k-1]; prev=k; }
  return o.normalize('NFC');
};
const NEG=-1e30;
function lse(a,b){ if (a<-1e29) return b; if (b<-1e29) return a; const m=Math.max(a,b); return m+Math.log(Math.exp(a-m)+Math.exp(b-m)); }
KP.makeLM = function(js){
  const ctx=js.ctx, V=js.V, N=js.N, memo=new Map();
  function lmp(h,c){
    const key=h+'\u0001'+c; const hit=memo.get(key); if (hit!==undefined) return hit;
    let v; const e=ctx[h];
    if (h===''){ v=((e[2][c]||0)+e[1]/V)/(e[0]+e[1]); }
    else { const lo=lmp(h.slice(1),c); v = (!e || e[0]===0) ? lo : ((e[2][c]||0)+e[1]*lo)/(e[0]+e[1]); }
    if (memo.size>2000000) memo.clear(); memo.set(key,v); return v;
  }
  return {lmp, N};
};
// 이 책에서 사람이 고친 글로 만든 작은 빈도표(캐시 언어 모델)를 원래 언어 모델과 섞는다.
// p = (1-λ)·원래 + λ·이 책. 이 책 글이 적을 때는 λ를 작게(글자 수 n에 따라 lamMax·n/(n+half)).
// lines: 고친 판독문 행들, chars: 판독 모델의 자모 목록(이 목록에 없는 글자에서는 문맥을 끊는다)
KP.cacheLM = function(base, lines, chars, lamMax=0.25, half=1500){
  const N=base.N, V=chars.length, ok=new Set(chars), ctx=new Map(); let n=0;
  const add=(h,c)=>{ let e=ctx.get(h); if (!e){ e=[0,0,new Map()]; ctx.set(h,e); } const v=e[2].get(c)||0; if (!v) e[1]++; e[2].set(c,v+1); e[0]++; };
  for (const line of lines){
    let seq='^'.repeat(N-1), st=N-1;   // 행 첫머리는 원래 언어 모델처럼 ^로 채운다
    for (const c of (line||'').normalize('NFD')){
      if (!ok.has(c)){ seq=''; st=0; continue; }   // 목록에 없는 글자(□, 띄어쓰기, 한자 등)에서 문맥을 끊는다
      seq+=c; const i=seq.length-1; n++;
      for (let h=0; h<=Math.min(N-1, i); h++) add(seq.slice(i-h,i), c);
    }
  }
  if (!n) return base;
  const lam=lamMax*n/(n+half), memo=new Map();
  function pc(h,c){
    const e=ctx.get(h);
    if (h===''){ return e ? ((e[2].get(c)||0)+e[1]/V)/(e[0]+e[1]) : 1/V; }
    const lo=pc(h.slice(1),c); return (!e) ? lo : ((e[2].get(c)||0)+e[1]*lo)/(e[0]+e[1]);
  }
  function lmp(h,c){
    const key=h+'\u0001'+c; const hit=memo.get(key); if (hit!==undefined) return hit;
    const v=(1-lam)*base.lmp(h,c)+lam*pc(h,c);
    if (memo.size>500000) memo.clear(); memo.set(key,v); return v;
  }
  return {lmp, N, lam, n};
};
KP.beam = function(lp, T, C, chars, LM, alpha=0.3, beta=1.0, Bw=10){
  const thr=Math.log(1e-3), pad='^'.repeat(LM.N-1);
  let beams=new Map([['',[0.0,NEG]]]);
  for (let t=0;t<T;t++){
    const o=t*C, cand=[]; for (let i=1;i<C;i++) if (lp[o+i]>thr) cand.push(i);
    const nb=new Map(); const get=(k)=>{ let e=nb.get(k); if (!e){ e=[NEG,NEG]; nb.set(k,e); } return e; };
    for (const [pre,[pb,pn]] of beams){
      const tot=lse(pb,pn); let e=get(pre); e[0]=lse(e[0], tot+lp[o]); const last=pre.length?pre[pre.length-1]:null;
      const ctx=(pad+pre).slice(-(LM.N-1));
      for (const i of cand){
        const ch=chars[i-1], lc=lp[o+i];
        if (ch===last){
          e=get(pre); e[1]=lse(e[1], pn+lc);
          if (pb>NEG){ const f=get(pre+ch); f[1]=lse(f[1], pb+lc+alpha*Math.log(LM.lmp(ctx,ch))+beta); }
        } else { const f=get(pre+ch); f[1]=lse(f[1], tot+lc+alpha*Math.log(LM.lmp(ctx,ch))+beta); }
      }
    }
    beams=new Map([...nb.entries()].map(([k,v])=>[k,v,lse(v[0],v[1])]).sort((a,b)=>b[2]-a[2]).slice(0,Bw).map(([k,v])=>[k,v]));
  }
  let bk='', bs=-Infinity; for (const [k,v] of beams){ const s=lse(v[0],v[1]); if (s>bs){ bs=s; bk=k; } }
  return bk.normalize('NFC');
};
KP.graphemes = function(s){
  try { return [...new Intl.Segmenter('ko',{granularity:'grapheme'}).segment(s)].length; } catch(e){ return s.length; }
};
// 두 면이 한 장에 나란히 찍힌 사진: 가운데 글자 없는 골을 찾아 오른쪽 면, 왼쪽 면으로 나눈다
KP.splitSpread = function(g){
  if (g.w < g.h*1.15) return [g];
  const W=g.w, H=g.h, b=binar(g), vl=open1d(b, W, H, Math.floor(H/4), true);
  const y0=Math.floor(H*0.1), y1=Math.floor(H*0.9), col=new Float64Array(W);
  for (let y=y0;y<y1;y++) for (let x=0;x<W;x++){ const i=y*W+x; col[x]+=b[i]&(1-vl[i]); }
  const k=Math.max(5, Math.round(W/60)|1), sm=convSame(Array.from(col), k);
  let best=-1, bv=Infinity; for (let x=Math.floor(W*0.38); x<Math.ceil(W*0.62); x++) if (sm[x]<bv){ bv=sm[x]; best=x; }
  const mid=Array.from(sm.slice(Math.floor(W*0.1), Math.ceil(W*0.9))).sort((u,v)=>u-v), med=mid[mid.length>>1];
  if (!(best>0) || bv > med*0.6) return [g];   // 가로로 넓은 사진은 거의 두 면이므로, 가운데가 꽤 옅기만 하면 나눈다
  const crop=(x0,x1)=>{ const w=x1-x0, d=new Uint8Array(w*H); for (let y=0;y<H;y++) d.set(g.d.subarray(y*W+x0, y*W+x1), y*w); return {w, h:H, d}; };
  return [crop(best, W), crop(0, best)];
};
// 필사본 펼친 면: 두 면 사이 틈이 행 사이 틈과 비슷해 골로는 못 찾는다. 대신 종이가 찍힌 폭의 한가운데를
// 두 면 사이로 보고(두 면 너비가 같다), 그 근처(±2%)에서 먹이 가장 옅은 곳을 고른다. 종이 폭을 못 찾으면 원래 방식.
// 장서각 등에서 책을 펼쳐 찍은 사진은 위아래 가장자리에 책을 누르는 검은 받침이 두 면 사이에 찍힌다.
// 위·아래 띠(높이 5%)에서 가운데 근처(30~70%)에 같은 자리로 짙은 덩어리가 있으면 그 가운데를 두 면 사이로 본다. 없으면 -1.
KP.gutterClamp = function(g){
  const W=g.w, H=g.h, band=Math.max(4, Math.floor(H*0.05)), lo=Math.floor(W*0.3), hi=Math.floor(W*0.7);
  const dark=(r0)=>{ const out=[]; let s=-1;
    for (let x=lo;x<=hi;x++){ let on=false;
      if (x<hi){ let n=0; for (let y=r0;y<r0+band;y++) if (g.d[y*W+x]<70) n++; on = n>band*0.5; }
      if (on && s<0) s=x; if (!on && s>=0){ const w=x-s; if (w>=W*0.005 && w<=W*0.08) out.push((s+x)/2); s=-1; } }
    return out; };
  const T=dark(0), B=dark(H-band); let best=-1;
  for (const a of T) for (const b of B) if (Math.abs(a-b)<=W*0.02){ const c=Math.round((a+b)/2); if (best<0 || Math.abs(c-W/2)<Math.abs(best-W/2)) best=c; }
  return best;
};
// 면에 먹이 거의 없는지(빈 면): 가운데 70% 안에서(책 가장자리 그림자는 빼고) 종이 밝기(중앙값)보다 60 넘게 어두운 점의 비율.
// 장서각 현씨양웅쌍린기로 재면 빈 면 0.0002~0.0013, 뒤표지 0.0045, 본문 몇 행만 있는 면 0.02, 본문 면 0.1 안팎
KP.inkRatio = function(g){
  const W=g.w, H=g.h, x0=Math.floor(W*0.15), x1=Math.floor(W*0.85), y0=Math.floor(H*0.15), y1=Math.floor(H*0.85), hist=new Int32Array(256);
  for (let y=y0;y<y1;y++) for (let x=x0;x<x1;x++) hist[g.d[y*W+x]]++;
  const n=(x1-x0)*(y1-y0); let need=n>>1, med=0; for (;med<256;med++){ need-=hist[med]; if (need<0) break; }
  let dk=0; for (let v=0; v<med-60; v++) dk+=hist[v];
  return n ? dk/n : 0;
};
// 두 쪽 사이 그림자: 위아래 여백(글이 없는 띠)에 가늘게 이어진 어두운 세로선을 near 근처(±span)에서 찾는다. 없으면 -1.
// 책이 사진 가운데에서 벗어나 찍히면 위아래 검은 받침(gutterClamp)이나 먹이 옅은 곳이 실제 쪽 경계와 어긋나서 이것을 먼저 본다(training/bulk_ocr.py margin_line과 같다)
KP.marginLine = function(g, near, span){
  const W=g.w, H=g.h, lo=Math.max(Math.floor(W*0.25), near-span), hi=Math.min(Math.floor(W*0.75), near+span);
  const k=Math.max(3, Math.floor(W/400))|1, win=Math.floor(W/50), ok=new Uint8Array(W).fill(1);
  for (const [r0,r1] of [[Math.floor(H*0.06),Math.floor(H*0.15)],[Math.floor(H*0.87),Math.floor(H*0.94)]]){
    const med=new Float64Array(W), col=new Uint8Array(r1-r0);
    for (let x=0;x<W;x++){ for (let y=r0;y<r1;y++) col[y-r0]=g.d[y*W+x]; const c=Array.from(col).sort((u,v)=>u-v); med[x]=c[c.length>>1]; }
    const p=convSame(Array.from(med), k);
    for (let x=lo;x<hi;x++){ const w=p.slice(Math.max(0,x-win), x+win).sort((u,v)=>u-v), base=w[w.length>>1]; if (!(p[x]<base-15 && base>140)) ok[x]=0; }
  }
  let best=-1, s=-1;
  for (let x=lo;x<=hi;x++){ const on=x<hi && ok[x];
    if (on && s<0) s=x;
    if (!on && s>=0){ if (x-s<=Math.max(3, W*0.006)){ const c=(s+x-1)>>1; if (best<0 || Math.abs(c-near)<Math.abs(best-near)) best=c; } s=-1; } }
  return best;
};
KP.splitSpreadPaper = function(g){
  if (g.w < g.h*1.15) return [g];
  const cx0=KP.gutterClamp(g), ml=KP.marginLine(g, cx0>0?cx0:Math.round(g.w/2), Math.floor(g.w*0.1)), cx=ml>0?ml:cx0;
  if (cx>0){ const W=g.w, H=g.h, crop=(x0,x1)=>{ const w=x1-x0, o=new Uint8Array(w*H); for (let y=0;y<H;y++) o.set(g.d.subarray(y*W+x0, y*W+x1), y*w); return {w, h:H, d:o}; }; return [crop(cx, W), crop(0, cx)]; }
  const W=g.w, H=g.h, y0=Math.floor(H*0.1), y1=Math.floor(H*0.9), paper=new Uint8Array(W);
  const hist=new Int32Array(256);
  for (let x=0;x<W;x++){
    hist.fill(0); for (let y=y0;y<y1;y++) hist[g.d[y*W+x]]++;
    let need=Math.floor((y1-y0)*0.8), v=0; for (;v<256;v++){ need-=hist[v]; if (need<0) break; }   // 80번째 백분위
    paper[x] = v>140 ? 1 : 0;
  }
  let L=-1, R=-1, s=-1;
  for (let x=0;x<=W;x++){ const on = x<W && paper[x]; if (on && s<0) s=x; if (!on && s>=0){ if (x-s > R-L){ L=s; R=x-1; } s=-1; } }
  if (R-L < W*0.7) return KP.splitSpread(g);
  const mid=Math.round((L+R)/2), b=binar(g), vl=open1d(b, W, H, Math.floor(H/4), true), col=new Float64Array(W);
  for (let y=y0;y<y1;y++) for (let x=0;x<W;x++){ const i=y*W+x; col[x]+=b[i]&(1-vl[i]); }
  const sm=convSame(Array.from(col), 9), d=Math.round(W*0.02);
  let best=mid; for (let x=Math.max(1,mid-d); x<Math.min(W-1,mid+d); x++) if (sm[x]<sm[best]) best=x;
  const crop=(x0,x1)=>{ const w=x1-x0, o=new Uint8Array(w*H); for (let y=0;y<H;y++) o.set(g.d.subarray(y*W+x0, y*W+x1), y*w); return {w, h:H, d:o}; };
  return [crop(best, W), crop(0, best)];
};
// 좌우가 뒤집혀 스캔된 면을 되돌린다
KP.flipH = function(g){
  const W=g.w, H=g.h, o=new Uint8Array(W*H);
  for (let y=0;y<H;y++){ const r=y*W; for (let x=0;x<W;x++) o[r+x]=g.d[r+W-1-x]; }
  return {w:W, h:H, d:o};
};
// 면 사진 너비를 학습 때(위키미디어 공용 스캔, 약 1500px)와 비슷하게 맞춘다
KP.normWidth = function(im){
  if (im.w>1700 || im.w<1000){ const ow=1500, oh=Math.max(1,Math.round(im.h*ow/im.w)); return resizeBilinear(im, ow, oh); }
  return im;
};
KP.H=H; KP.MAXW=MAXW;
// ---------- 협주(작은 글씨 두 줄) 찾기 (seg.py의 note_spans·extend_spans와 같다) ----------
// 행 상자 하나를 위에서 아래로 훑어, 가운데가 비고 양쪽 줄이 다 작은 글자이며 두 줄이 끊기는 자리가 서로 다른 구간을 찾는다.
// 돌려주는 것: [[y0, y1, xv], ...] (상자 안 좌표, xv는 두 줄을 가르는 x). 실제로 협주로 읽을지는 판독 확신도로 다시 가린다(page).
function boolRuns(v, n){ const out=[]; let s=-1; for (let i=0;i<=n;i++){ const x=i<n&&v[i]; if (x&&s<0) s=i; if (!x&&s>=0){ out.push([s,i]); s=-1; } } return out; }
KP.noteSpans = function(im, box, w0, top){
  const [x0,y0,x1,y1]=box, w=x1-x0, h=y1-y0; if (w<10 || h<20) return [];
  const sub=new Uint8Array(w*h); for (let y=0;y<h;y++) for (let x=0;x<w;x++) sub[y*w+x]=im.d[(y0+y)*im.w+x0+x];
  const b=binar({w,h,d:sub}), m=Math.trunc(w*0.05);
  for (let y=0;y<h;y++){ for (let x=0;x<m;x++) b[y*w+x]=0; for (let x=w-m;x<w;x++) b[y*w+x]=0; }
  w0 = w0 || w;
  const win=Math.max(10, Math.trunc(w0*(top?0.8:1.5))), step=Math.max(2, Math.trunc(win/8));   // top: 앞 행에서 넘어온 짧은 협주를 행 맨 위에서 찾을 때
  const sure=new Int32Array(h), maybe=new Uint8Array(h), xsv=new Float64Array(h);
  const lo=Math.trunc(w*0.3), hi=Math.trunc(w*0.7);
  for (let s0=0; s0<Math.max(1,h-win+1); s0+=step){
    const p=new Float64Array(w); let tot=0;
    for (let y=s0;y<s0+win && y<h;y++) for (let x=0;x<w;x++) if (b[y*w+x]){ p[x]++; tot++; }
    if (tot<win*w*0.02) continue;
    const ps=new Float64Array(w); let pmax=0;
    for (let x=0;x<w;x++){ let s=0; for (let i=x-2;i<=x+2;i++) if (i>=0&&i<w) s+=p[i]; ps[x]=s/5; pmax=Math.max(pmax,ps[x]); }   // np.convolve(...,'same')
    let xv=lo; for (let x=lo;x<hi;x++) if (ps[x]<ps[xv]) xv=x;
    let L=0; for (let x=0;x<xv;x++) L+=p[x]; const R=tot-L;
    if (!(ps[xv]<0.15*pmax && Math.min(L,R)>0.2*tot)) continue;
    const nwin=Math.min(win,h-s0), rl=new Uint8Array(nwin), rr=new Uint8Array(nwin); let ml=0, mr=0;
    for (let y=0;y<nwin;y++){ let a=0, c=0; const row=(s0+y)*w; for (let x=0;x<xv;x++) a+=b[row+x]; for (let x=xv;x<w;x++) c+=b[row+x]; rl[y]=a>1; rr[y]=c>1; ml+=rl[y]; mr+=rr[y]; }
    if (ml/nwin<0.3 || mr/nwin<0.3) continue;
    for (let y=s0;y<s0+nwin;y++){ maybe[y]=1; xsv[y]=xv; }
    const il=boolRuns(rl,nwin).map(r=>r[1]-r[0]), ir=boolRuns(rr,nwin).map(r=>r[1]-r[0]);
    if (il.length<2 || ir.length<2) continue;
    let both=0, any=0; for (let y=0;y<nwin;y++){ const bl=!rl[y], br=!rr[y]; if (bl&&br) both++; if (bl||br) any++; }
    const agree=both/Math.max(1,any), all=il.concat(ir).sort((a,c)=>a-c), n=all.length, med=n%2?all[(n-1)/2]:(all[n/2-1]+all[n/2])/2;
    if (med/w0<0.6 && agree<0.12) for (let y=s0;y<s0+nwin;y++) sure[y]++;
  }
  let spans=[];
  for (const [s,e] of boolRuns(maybe,h)){
    let ok=false; for (let y=s;y<e;y++) if (sure[y]>=(top?1:3)){ ok=true; break; }
    if (!ok || e-s<(top?0.4:0.9)*w0 || (top && s>=0.5*w0)) continue;
    const xs=Array.from(xsv.slice(s,e)).sort((a,c)=>a-c), k=xs.length, xv=Math.trunc(k%2?xs[(k-1)/2]:(xs[k/2-1]+xs[k/2])/2);
    spans.push([s,e,xv]);
  }
  if (top) spans=spans.slice(0,1);
  // 시작 다듬기: 창 단위로 잡아 위쪽 본문 글자 끝이 섞여 들어오기 쉽다. 시작점 근처(-0.5~+0.8 w0)에서
  // 행 전체가 빈 줄이 가장 길게 이어진 곳(본문 글자와 협주 사이의 틈) 끝으로 시작을 옮긴다
  const blank=new Uint8Array(h); for (let y=0;y<h;y++){ let a=0; for (let x=0;x<w;x++) a+=b[y*w+x]; blank[y]=a<=1; }
  const bruns=boolRuns(blank,h);
  spans=spans.map(([s,e,xv])=>{
    let best=null; for (const [q0,q1] of bruns) if (s-0.5*w0<=q1 && q1<=s+0.8*w0 && q1-q0>=3 && q1<e){ const c=[q1-q0,q1]; if (!best || c[0]>best[0] || (c[0]===best[0] && c[1]>best[1])) best=c; }
    return [best?best[1]:s, e, xv];
  }).filter(([s,e])=>e-s>=(top?0.4:0.6)*w0);
  // 한쪽 줄이 먼저 끝나 한 줄만 남은 곳까지 협주로 늘린다
  const oneSide=(a,c,xv)=>{ let L=0,R=0; for (let y=a;y<c;y++){ const row=y*w; for (let x=0;x<xv-2;x++) L+=b[row+x]; for (let x=xv+2;x<w;x++) R+=b[row+x]; } const t=L+R; return t>0 && Math.min(L,R)<0.15*t; };
  const st=Math.max(2, Math.trunc(w0*0.3));
  return spans.map(([s,e,xv])=>{
    let y=e; while (y<h && oneSide(y,Math.min(h,y+st),xv)) y+=st;
    let e2=e; for (let yy=e; yy<Math.min(h,y); yy++){ let a=0; for (let x=0;x<w;x++) a+=b[yy*w+x]; if (a>1) e2=yy+1; }
    return [s, e2, xv];   // 위쪽으로는 늘리지 않는다(본문 글자를 협주로 끌어들이기 쉬움)
  });
};
// 앞 행(boxA)의 협주가 세 번째 잔글씨 줄로 넘쳐 왼쪽 행 상자(boxB)의 오른쪽 가장자리에 끼어 든 것을 찾는다(seg.py note_strip과 같다).
// span=[y0,y1] 앞 행 협주의 위아래(쪽 좌표). 찾으면 그 줄기의 상자 [x0,y0,x1,y1](쪽 좌표), 없으면 null.
function subBin(im,x0,y0,x1,y1){ const w=x1-x0, h=y1-y0, d=new Uint8Array(w*h); for (let y=0;y<h;y++) for (let x=0;x<w;x++) d[y*w+x]=im.d[(y0+y)*im.w+x0+x]; return {w,h,b:binar({w,h,d})}; }
KP.noteStrip = function(im, boxA, span, boxB, w0){
  const [ya,yb]=span, bx0=boxB[0], bx1=Math.min(boxB[2],boxA[0]);
  const yt=Math.min(yb, ya+Math.trunc(4*w0));   // 세 번째 줄은 협주 맨 위 높이에서 다시 시작한다
  if (bx1-bx0<10 || yt-ya<10) return null;
  const {w,h,b}=subBin(im,bx0,ya,bx1,yt);
  const p=new Float64Array(w); for (let y=0;y<h;y++) for (let x=0;x<w;x++) p[x]+=b[y*w+x];
  const ps=new Float64Array(w); let pm=0; for (let x=0;x<w;x++){ ps[x]=((x>0?p[x-1]:0)+p[x]+(x<w-1?p[x+1]:0))/3; pm=Math.max(pm,ps[x]); }
  const on=new Uint8Array(w); for (let x=0;x<w;x++) on[x]=ps[x]>0.1*pm;
  let gs=[]; for (const [s,e] of boolRuns(on,w)){ if (gs.length && s-gs[gs.length-1][1]<2) gs[gs.length-1][1]=e; else gs.push([s,e]); }
  gs=gs.filter(q=>q[1]-q[0]>=3);
  if (gs.length<2) return null;
  const wd=q=>q[1]-q[0], [g0,g1]=gs[gs.length-1], prev=gs.slice(0,-1);
  if (!(0.15*w0<=wd(gs[gs.length-1]) && wd(gs[gs.length-1])<=0.6*w0)) return null;
  const pl=prev[prev.length-1], pl2=prev[prev.length-2];
  if (!(wd(pl)>0.6*w0 || (pl2 && wd(pl)<=0.6*w0 && wd(pl2)<=0.6*w0))) return null;
  const y0a=Math.max(0, ya-Math.trunc(w0)), S=subBin(im,bx0+g0,y0a,bx0+g1,yb);
  const rows=new Uint8Array(S.h); for (let y=0;y<S.h;y++){ let a=0; for (let x=0;x<S.w;x++) a+=S.b[y*S.w+x]; rows[y]=a>1; }
  const rs=boolRuns(rows,S.h); if (!rs.length) return null;
  let [r0,r1]=rs[0];   // 맨 위 먹 덩어리부터 0.5 w0 넘게 비는 데까지를 한 줄기로 본다
  for (const [a,c] of rs.slice(1)){ if (a-r1>0.5*w0) break; r1=c; }
  if (r1-r0<0.4*w0 || r1-r0>0.8*(yb-ya)) return null;
  return [bx0+g0, y0a+r0, bx0+g1, y0a+r1];
};
// 다른 상자 안에 대부분(60% 넘게) 들어가는 좁은 상자는 뺀다(협주 한 줄을 따로 잡은 것). 오른쪽 행부터.
KP.dropInner = function(bs){
  const area=b=>Math.max(1,(b[2]-b[0])*(b[3]-b[1]));
  return bs.filter((b,i)=>!bs.some((o,j)=>j!==i && area(o)>area(b) && (o[2]-o[0])>(b[2]-b[0]) &&
    Math.max(0,Math.min(b[2],o[2])-Math.max(b[0],o[0]))*Math.max(0,Math.min(b[3],o[3])-Math.max(b[1],o[1]))>0.6*area(b)));
};

// fillGaps(): 필사본 행 찾기 모델이 놓친 행을 메운다(규장각 여와록 6쪽: 가운데 한 행과 맨 왼쪽 행을 놓침).
// 찾은 행들의 폭(가운데값 W)과 행 사이(가운데값 pitch)를 재고, ① 이웃한 두 상자 사이가 행 하나 넘게 벌어진 곳,
// ② 맨 바깥 상자의 바깥 행 하나 자리(양쪽 2개까지)에 먹이 본문 행처럼 세로로 이어져 있으면 상자를 더한다.
// 먹 기준: 찾은 행들 안의 밝기 10%·90% 가운데. 행처럼 보는 조건: 먹 있는 줄의 비율과 먹 양이 찾은 행들의 절반 넘고 2배 넘지 않으며,
// 먹이 몇 픽셀 폭(테두리선·괘선)에 몰려 있지 않을 것. 단이 여럿인 면(tiers)과 행이 셋보다 적은 면은 건드리지 않는다.
const median = a => { const s=a.slice().sort((p,q)=>p-q), n=s.length; return n ? (n%2 ? s[(n-1)/2] : (s[n/2-1]+s[n/2])/2) : 0; };
KP.fillGaps = function(bs, g){
  if (!bs || bs.length<3 || bs.tiers>1) return bs;
  const W=median(bs.map(b=>b[2]-b[0])), cs=bs.map(b=>(b[0]+b[2])/2);
  let pitch=median(cs.slice(1).map((c,i)=>cs[i]-c).filter(d=>d>0)); if (!(pitch>0.8*W)) pitch=Math.max(pitch, 1.1*W);
  const top=Math.round(median(bs.map(b=>b[1]))), bot=Math.round(median(bs.map(b=>b[3])));
  if (bot-top<3*W) return bs;
  const px=[]; for (const b of bs) for (let y=Math.max(0,b[1]); y<Math.min(g.h,b[3]); y+=7) for (let x=Math.max(0,b[0]); x<Math.min(g.w,b[2]); x+=3) px.push(g.d[y*g.w+x]);
  const lo=pctl(px,10), hi=pctl(px,90); if (hi-lo<40) return bs;
  const thr=(lo+hi)/2;
  const stat=(x0,x1)=>{ x0=Math.max(0,Math.round(x0)); x1=Math.min(g.w,Math.round(x1)); const w=x1-x0; if (w<0.6*W) return null;
    let rowsInk=0, n=0, tot=0; const colc=new Float64Array(w);
    for (let y=Math.max(0,top); y<Math.min(g.h,bot); y+=2){ let c=0; for (let x=x0;x<x1;x++) if (g.d[y*g.w+x]<thr){ c++; colc[x-x0]++; } n++; tot+=c; if (c>0.08*w) rowsInk++; }
    const sc=Array.from(colc).sort((p,q)=>q-p), k=Math.max(1,Math.round(0.15*w)); let topk=0; for (let i=0;i<k;i++) topk+=sc[i];
    return {frac:rowsInk/Math.max(1,n), mean:tot/Math.max(1,n*w), conc: tot ? topk/tot : 1}; };
  const ref=bs.map(b=>stat(b[0],b[2])).filter(Boolean); if (!ref.length) return bs;
  const rf=median(ref.map(r=>r.frac)), rm=median(ref.map(r=>r.mean));
  const cands=[];
  for (let i=0;i+1<bs.length;i++){ const span=cs[i]-cs[i+1], k=Math.round(span/pitch)-1; for (let j=1;j<=k;j++) cands.push(cs[i]-j*span/(k+1)); }
  for (let j=1;j<=2;j++){ cands.push(cs[cs.length-1]-j*pitch); cands.push(cs[0]+j*pitch); }
  const out=bs.slice();
  for (const c of cands){
    const x0=c-W/2, x1=c+W/2; if (x0<0 || x1>g.w) continue;
    if (out.some(b=>Math.min(b[2],x1)-Math.max(b[0],x0)>0.3*W)) continue;
    const st=stat(x0,x1); if (!st) continue;
    if (st.frac>=Math.max(0.3,0.5*rf) && st.mean>=0.5*rm && st.mean<=2*rm && st.conc<0.6) out.push([Math.round(x0), top, Math.round(x1), bot]);
  }
  if (out.length===bs.length) return bs;
  const r=out.sort((p,q)=>q[0]-p[0]); r.added=out.length-bs.length; return r;
};

window.KP = KP;
})();
