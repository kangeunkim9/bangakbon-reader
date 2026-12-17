# 한글 고소설 자동 판독기 대량 판독 (Colab에서 돌림)
#
# 쓰는 법
#   1) 드라이브 '방각본_판독기/판독할_PDF' 폴더에 PDF를 넣는다.
#      위키미디어 공용 파일은 같은 폴더의 commons.txt에 'File:…pdf' 이름을 한 줄에 하나씩 적어도 된다.
#   2) Colab에서 이 파일을 실행한다(런타임 유형은 GPU 권장, CPU도 된다).
#   3) '방각본_판독기/판독결과'에 책마다 .json(판독기에서 불러오기용)과 .txt(판독문)가 생긴다.
#   4) 판독기에 같은 PDF와 .json을 함께 끌어다 놓고 '판독 시작'을 누르면, 다시 읽지 않고 바로 검수 화면이 뜬다.
#
# 행 나누기는 판독기와 같은 seg.py를 GitHub에서 받아 쓴다. 판독은 학습 때와 같은 전처리(prep)를 쓴다.
import os, io, re, sys, json, glob, time, unicodedata, subprocess
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'regex', 'pymupdf'], check=False)
import numpy as np, cv2, fitz, regex, requests
from PIL import Image, ImageOps
from scipy.signal import find_peaks

ROOT = os.environ.get('BANGAKBON_ROOT', '/content/drive/MyDrive/방각본_판독기')
IN, OUT = ROOT + '/5_판독할_PDF', ROOT + '/6_판독결과'
REPO = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
UA = {'User-Agent': 'KoreanWoodblockOCR/0.1 (https://kangeunkim9.github.io; academic research) python-requests'}
H, MAXW = 64, 1600
nfc = lambda s: unicodedata.normalize('NFC', s)
G = lambda s: regex.findall(r'\X', nfc(s))

# ---------- 행 나누기: 판독기(engine.js)와 같은 규칙 ----------
def binar(im):
    g = np.asarray(im.convert('L'))
    return (cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 12) > 0).astype(np.uint8)
_seg_src = os.environ.get('BANGAKBON_SEG') and open(os.environ['BANGAKBON_SEG'], encoding='utf-8').read() \
           or requests.get(REPO + 'web/src/seg.py', timeout=60).text
exec(_seg_src)          # vbounds(), segment()

def split_spread(im):
    """두 면이 나란히 찍힌 사진이면 가운데 골에서 나눠 [(오른쪽), (왼쪽)]. 아니면 [(전체)]. (KP.splitSpread와 같은 규칙)"""
    sx = im.info.get('split_x')
    if sx:
        W, Hh = im.size; return [(im.crop((sx, 0, W, Hh)), '오른쪽', [sx, W]), (im.crop((0, 0, sx, Hh)), '왼쪽', [0, sx])]
    W, Hh = im.size
    if W < Hh * 1.15: return [(im, '', None)]
    b = binar(im); vl = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((Hh // 4, 1), np.uint8))
    col = (b & (1 - vl))[int(Hh * 0.1):int(Hh * 0.9)].sum(0).astype(float)
    k = max(5, round(W / 60) | 1); sm = np.convolve(col, np.ones(k) / k, 'same')
    lo, hi = int(W * 0.38), int(np.ceil(W * 0.62)); x = lo + int(np.argmin(sm[lo:hi]))
    med = float(np.median(sm[int(W * 0.1):int(np.ceil(W * 0.9))]))
    if sm[x] > med * 0.6: return [(im, '', None)]
    return [(im.crop((x, 0, W, Hh)), '오른쪽', [x, W]), (im.crop((0, 0, x, Hh)), '왼쪽', [0, x])]

def gutter_clamp(im):
    """펼쳐 찍은 사진 위아래 가장자리의 검은 받침(두 면 사이)을 찾아 그 x를, 없으면 -1. (KP.gutterClamp와 같은 규칙)"""
    W, Hh = im.size; g = np.asarray(im.convert('L')); band = max(4, int(Hh * 0.05)); lo, hi = int(W * 0.3), int(W * 0.7)
    def dark(rows):
        on = ((rows[:, lo:hi] < 70).sum(0) > band * 0.5).tolist() + [False]; out = []; s = -1
        for i, v in enumerate(on):
            if v and s < 0: s = i
            if not v and s >= 0:
                if W * 0.005 <= i - s <= W * 0.08: out.append(lo + (s + i) / 2)
                s = -1
        return out
    best = -1
    for a in dark(g[:band]):
        for b in dark(g[Hh - band:]):
            if abs(a - b) <= W * 0.02:
                c = round((a + b) / 2)
                if best < 0 or abs(c - W / 2) < abs(best - W / 2): best = c
    return best

def margin_line(im, near, span):
    """위아래 여백(글이 없는 띠)에 세로로 이어진 어두운 선(두 쪽 사이 그림자)을 near 근처(±span)에서 찾는다. 없으면 -1"""
    W, Hh = im.size; g = np.asarray(im.convert('L'), dtype=np.float32)
    bands = [g[int(Hh * 0.06):int(Hh * 0.15)], g[int(Hh * 0.87):int(Hh * 0.94)]]
    lo, hi = max(int(W * 0.25), near - span), min(int(W * 0.75), near + span)
    ok = None
    for b in bands:
        p = np.median(b, axis=0); k = max(3, W // 400) | 1; p = np.convolve(p, np.ones(k) / k, 'same')
        base = np.array([np.median(p[max(0, x - W // 50):x + W // 50]) for x in range(W)])
        dark = (p < base - 15) & (base > 140)
        ok = dark if ok is None else (ok & dark)
    xs = [x for x in range(lo, hi) if ok[x]]
    if not xs: return -1
    # 붙어 있는 덩어리마다 가운데, near에 가장 가까운 것
    runs = []; s = xs[0]; prev = xs[0]
    for x in xs[1:] + [None]:
        if x is None or x != prev + 1:
            if prev - s + 1 <= max(3, W * 0.006): runs.append((s + prev) // 2)   # 가는 선만(글자 줄은 굵다)
            s = x
        prev = x if x is not None else prev
    if not runs: return -1
    return min(runs, key=lambda c: abs(c - near))

def split_spread_paper(im):
    """필사본 펼친 면: 위아래 검은 받침이 보이면 그 자리에서, 아니면 종이가 찍힌 폭의 한가운데 근처(±2%)에서
    먹이 가장 옅은 곳으로 나눈다. (KP.splitSpreadPaper와 같은 규칙)"""
    sx = im.info.get('split_x')
    if sx:
        W, Hh = im.size; return [(im.crop((sx, 0, W, Hh)), '오른쪽', [sx, W]), (im.crop((0, 0, sx, Hh)), '왼쪽', [0, sx])]
    W, Hh = im.size
    if W < Hh * 1.15: return [(im, '', None)]
    x0 = gutter_clamp(im); m = margin_line(im, x0 if x0 > 0 else W // 2, int(W * 0.1)); x = m if m > 0 else x0
    if x > 0: return [(im.crop((x, 0, W, Hh)), '오른쪽', [x, W]), (im.crop((0, 0, x, Hh)), '왼쪽', [0, x])]
    g = np.asarray(im.convert('L'), dtype=np.float32)[int(Hh * 0.1):int(Hh * 0.9)]
    paper = np.percentile(g, 80, axis=0) > 140
    best = (0, 0, -1); s = None
    for x in range(W + 1):
        on = x < W and paper[x]
        if on and s is None: s = x
        if not on and s is not None:
            if x - s > best[0]: best = (x - s, s, x - 1)
            s = None
    if best[0] < W * 0.7: return split_spread(im)
    mid = round((best[1] + best[2]) / 2)
    b = binar(im); vl = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((Hh // 4, 1), np.uint8))
    col = (b & (1 - vl))[int(Hh * 0.1):int(Hh * 0.9)].sum(0).astype(float); sm = np.convolve(col, np.ones(9) / 9, 'same')
    d = round(W * 0.02); lo = max(1, mid - d); x = lo + int(np.argmin(sm[lo:min(W - 1, mid + d)]))
    return [(im.crop((x, 0, W, Hh)), '오른쪽', [x, W]), (im.crop((0, 0, x, Hh)), '왼쪽', [0, x])]

def norm_width(im):
    W, Hh = im.size
    if W > 1700 or W < 1000: return im.resize((1500, max(1, round(Hh * 1500 / W))), Image.BILINEAR)
    return im

# ---------- 필사본 행 나누기: 판독기와 같은 NDLOCR-Lite 행 찾기 모델(page.src.html layoutBoxes·segFromBoxes와 같음) ----------
_LAY = None
def photo_box(img):
    """흰 종이 위에 원문 사진을 작게 붙인 면: 사진 테두리 안 자리 (x0,y0,x1,y1). 여백이 넓지 않으면 None (page.src.html photoBox와 같음)"""
    g = np.asarray(img.convert('L'))[::2, ::2] < 235; H, W = g.shape
    col, row = g.sum(0), g.sum(1); x0, x1 = 0, W - 1
    while x0 < W and col[x0] < H * 0.3: x0 += 1
    while x1 > 0 and col[x1] < H * 0.3: x1 -= 1
    rw = (x1 - x0) * 0.5; y0, y1 = 0, H - 1
    while y0 < H and g[y0].sum() < rw: y0 += 1
    while y1 > 0 and g[y1].sum() < rw: y1 -= 1
    if x1 - x0 < W * 0.2 or y1 - y0 < H * 0.2 or (x1 - x0) * (y1 - y0) > 0.8 * W * H: return None
    return 2 * x0, 2 * y0, 2 * x1 + 2, 2 * y1 + 2

def layout_boxes(img, inner=False):
    """본문 행(세로 상자)을 6개보다 적게 찾으면 사진 테두리 안만 잘라 다시 찾는다(page.src.html layoutBoxes와 같음)"""
    r0 = layout_boxes0(img); nv = lambda bs: sum(1 for b in bs if b[3] - b[1] >= b[2] - b[0])   # 세로 상자(본문 행)만 센다
    if inner or nv(r0) >= 6: return r0
    pb = photo_box(img)
    if not pb: return r0
    x0, y0, x1, y1 = pb; r = layout_boxes(img.crop(pb), True)
    return [[b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0] for b in r] if nv(r) > nv(r0) else r0

def layout_boxes0(img):
    """펼친 사진 전체 → 본문 행 상자 [x0,y0,x1,y1]. 800x800 검은 바탕 왼쪽 위에 줄여 붙이고, 점수 0.3 넘는 2번(본문 행) 꼬리표만."""
    global _LAY
    if _LAY is None:
        import onnxruntime as ort
        b = b''.join(requests.get(REPO + f'web/ndl_layout_{i}.wasm', timeout=120).content for i in range(5))
        _LAY = ort.InferenceSession(b, providers=['CPUExecutionProvider'])
    S = 800; W, Hh = img.size; m = max(W, Hh)
    c = Image.new('RGB', (S, S), 'black'); c.paste(img.convert('RGB').resize((round(W * S / m), round(Hh * S / m)), Image.LANCZOS), (0, 0))
    a = (np.asarray(c, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    o = _LAY.run(None, {'images': a.transpose(2, 0, 1)[None].astype(np.float32), 'orig_target_sizes': np.array([[S, S]], np.int64)})
    d = dict(zip([x.name for x in _LAY.get_outputs()], o)); k = m / S
    return [(bx * k).round().astype(int).tolist() for l, bx, sc in zip(d['labels'][0], d['boxes'][0], d['scores'][0]) if sc > 0.3 and int(l) == 2]

def box_crop(im, b):
    """행 상자 하나 → 행 그림(기운 행은 곧게 세움, 판독기 prepLineBox와 같은 자리)"""
    x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(im.size[0] - 1, b[2]), min(im.size[1], b[3])
    try: r = crop_skew(im.convert('L'), [x0, y0, x1, y1])
    except Exception: r = None
    return Image.fromarray(r[0]) if r is not None else im.crop((max(0, x0 - 3), y0, x1 + 3, y1))

class Crops(list):
    """행 그림 목록. 행 찾기 모델로 잘랐으면 .boxes(면 안 상자)와 .w0(행 폭 기준)이 붙는다"""
    boxes = None; w0 = None

FILL_GAPS = globals().get('FILL_GAPS', True)
def pilsa_faces(g):
    """필사본 펼친 사진 → [(면 그림(너비 맞춤), 쪽 이름, 행 그림들)] (판독기와 같은 방식).
    행 찾기 모델이 면에서 6행 넘게 찾으면 그 상자로 자르고, 아니면 규칙(segment)으로 나눈다."""
    try: lb = layout_boxes(g)
    except Exception as ex: print('  행 찾기 모델을 못 써서 규칙으로 나눔:', ex, flush=True); lb = []
    out = []
    for im0, side, sp in split_spread_paper(g):
        x0 = sp[0] if sp else 0; im = norm_width(im0); sc = im.size[0] / im0.size[0]
        mb = [[round((b[0] - x0) * sc), round(b[1] * sc), round((b[2] - x0) * sc), round(b[3] * sc)] for b in lb
              if sp is None or sp[0] <= (b[0] + b[2]) / 2 < sp[1]]
        bs = drop_inner(clean_boxes(mb, im.size[0], im.size[1])) if len(mb) >= 1 else []   # 필사본은 행이 몇 개뿐인 면도 찾은 행을 쓴다(판독기와 같음)
        if FILL_GAPS: bs = fill_gaps(bs, np.asarray(im.convert('L')))   # 행 찾기 모델이 놓친 행 메우기(판독기 KP.fillGaps)
        if len(bs) >= 1:   # 행 상자와 행 폭 기준(w0, 판독기 segFromBoxes와 같음)도 함께 넘긴다(협주 찾기에 씀)
            crops = Crops(box_crop(im, b) for b in bs); crops.boxes = bs; crops.w0 = 0.85 * float(np.median([b[2] - b[0] for b in bs]))
        else:
            try: t, bt, cols = segment(im)[:3]; crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
            except Exception: crops = []
        out.append((im, side, crops))
    return out

def page_gray(doc, i):
    """판독기와 같게: 그림이 하나면 그 그림, 아니면 200dpi로 그린 면."""
    pg = doc[i]; imgs = pg.get_images(full=True)
    if len(imgs) == 1:
        d = doc.extract_image(imgs[0][0])
        im = Image.open(io.BytesIO(d['image'])).convert('L')
        if im.width > 300: return im
    pix = pg.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
    im = Image.frombytes('L', (pix.width, pix.height), pix.samples)
    # 두 쪽을 따로 찍은 그림 둘을 한 면에 나란히 놓은 PDF는 그 경계에서 나눈다(판독기 pagesOf와 같은 규칙)
    try:
        bb = sorted([tuple(x['bbox']) for x in pg.get_image_info()], key=lambda r: r[0]); W0 = pg.rect.width
        if len(bb) == 2 and bb[1][0] >= bb[0][2] - 0.02 * W0 and bb[0][2] - bb[0][0] > 0.3 * W0 and bb[1][2] - bb[1][0] > 0.3 * W0:
            im.info['split_x'] = round(((bb[0][2] + bb[1][0]) / 2 - pg.rect.x0) / W0 * im.width)
    except Exception: pass
    return im

# ---------- 판독 모델 ----------
def prep_arr(im):
    im = ImageOps.autocontrast(im.convert('L').rotate(90, expand=True), cutoff=1)
    w, h = im.size; nw = min(MAXW, max(32, int(w * H / h)))
    return 1.0 - np.asarray(im.resize((nw, H), Image.BILINEAR), dtype=np.float32) / 255.0

class Reader:
    def __init__(self, path):
        self.label = os.path.basename(path)
        if path.endswith('.pt'):
            import torch, torch.nn as nn
            ck = torch.load(path, map_location='cpu'); self.chars = ck['chars']
            class CRNN(nn.Module):
                def __init__(s, n):
                    super().__init__()
                    def blk(i, o, pool): return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True)] + ([nn.MaxPool2d(pool)] if pool else [])
                    s.cnn = nn.Sequential(*blk(1, 64, (2, 2)), *blk(64, 128, (2, 2)), *blk(128, 256, None),
                                          *blk(256, 256, (2, 1)), *blk(256, 384, None), *blk(384, 384, (2, 1)), nn.Dropout2d(0.1))
                    s.rnn = nn.LSTM(384 * (H // 16), 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25)
                    s.fc = nn.Linear(512, n)
                def forward(s, x):
                    f = s.cnn(x); b, c, h, w = f.shape
                    y, _ = s.rnn(f.permute(0, 3, 1, 2).reshape(b, w, c * h)); return s.fc(y)
            self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.m = CRNN(len(self.chars) + 1).to(self.dev); self.m.load_state_dict(ck['state']); self.m.eval(); self.torch = torch
        else:   # 웹용 ONNX(한 번에 한 행)
            import onnxruntime as ort
            self.s = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
            self.chars = json.load(open(os.environ['BANGAKBON_CHARSET'], encoding='utf-8'))['chars']; self.torch = None
    def decode(self, lp):
        k = lp.argmax(-1); out, prev = [], 0
        for c in k:
            if c != prev and c: out.append(self.chars[c - 1])
            prev = c
        m = lp.max(-1); keep = k > 0
        conf = float(np.exp(m[keep]).mean()) if keep.any() else 0.0
        return nfc(''.join(out)), conf
    def read(self, arrs, bs=32):
        res = []
        if self.torch is None:
            for a in arrs:
                y = self.s.run(None, {'x': a[None, None]})[0][0]
                y = y - y.max(-1, keepdims=True); y = y - np.log(np.exp(y).sum(-1, keepdims=True)); res.append(self.decode(y))
            return res
        torch = self.torch
        with torch.no_grad():
            for i in range(0, len(arrs), bs):
                ch = arrs[i:i + bs]; W = max(a.shape[1] for a in ch); x = np.zeros((len(ch), 1, H, W), np.float32)
                for j, a in enumerate(ch): x[j, 0, :, :a.shape[1]] = a
                y = self.m(torch.from_numpy(x).to(self.dev)).log_softmax(-1).cpu().numpy()
                res += [self.decode(r) for r in y]
        return res

def newest_model():
    """드라이브에 학습한 모델(.pt)이 있으면 그것, 없으면 판독기에 올린 공개 모델(ONNX)을 GitHub에서 받는다."""
    for v in (9, 8, 7):
        p = f'{ROOT}/1_모델/gyeongpan_model_v{v}.pt'
        if os.path.exists(p): return p
    html = requests.get(REPO + 'web/index.html', timeout=60).text
    m = re.search(r"model: \[([^\]]+)\]", html); cs = re.search(r"charset: '([^']+)'", html)
    parts = re.findall(r"'([^']+\.wasm)'", m.group(1)); os.makedirs('/content/bangakbon_model', exist_ok=True)
    dst = '/content/bangakbon_model/' + parts[0].rsplit('_', 1)[0] + '.onnx'
    if not os.path.exists(dst):
        print('드라이브에 학습 모델이 없어 판독기의 공개 모델을 받습니다:', ', '.join(parts))
        data = b''.join(requests.get(REPO + 'web/' + p, timeout=300).content for p in parts); open(dst, 'wb').write(data)
    cpath = '/content/bangakbon_model/' + cs.group(1)
    open(cpath, 'wb').write(requests.get(REPO + 'web/' + cs.group(1), timeout=60).content)
    os.environ['BANGAKBON_CHARSET'] = cpath
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime'], check=False)
    return dst

# ---------- 한 면 / 한 책 ----------
def read_face(R, im, no, side, split, srcW, srcH):
    """처음 6행이 흐리면 좌우가 뒤집혀 스캔된 면인지 뒤집어 읽어 보고, 확실히 나으면 그쪽을 쓴다."""
    q = _read_face(R, im, no, side, split, srcW, srcH)
    c0 = float(np.mean(q['conf'][:6])) if q.get('conf') else 0.0
    if q['status'] != 'empty' and c0 < 0.8:
        q2 = _read_face(R, ImageOps.mirror(im), no, side, split, srcW, srcH)
        c1 = float(np.mean(q2['conf'][:6])) if q2.get('conf') else 0.0
        if c1 >= 0.85 and c1 > c0 + 0.15: q2['flipped'] = True; return q2
    return q

def _read_face(R, im, no, side, split, srcW, srcH):
    im = norm_width(im)
    q = {'no': no, 'side': side, 'split': split, 'srcW': srcW, 'srcH': srcH, 'W': im.width, 'H': im.height}
    try: t, bt, cols = segment(im)[:3]
    except Exception: t, bt, cols = 0, im.height, []
    cols = [[int(a), int(c)] for a, c in cols]; q.update(t=int(t), bt=int(bt), cols=cols)
    if len(cols) < 6: q.update(cols=[], lines=[], conf=[], status='empty'); return q
    arrs = [prep_arr(im.crop((max(0, a - 3), t, c + 3, bt))) for a, c in cols]
    out = R.read(arrs); q['lines'] = [s for s, _ in out]; q['conf'] = [round(c, 3) for _, c in out]
    # 면 첫머리·끝의 판심(책 이름·어미·장수)이나 광곽(테두리) 줄: 판독기와 같은 규칙으로 '뺌' 표시(되살릴 수 있게 지우지는 않음)
    junk = lambda s, c: c < 0.6 or len(G(s)) <= 2 or (len(G(s)) <= 3 and c < 0.9)
    n = len(q['lines']); rm = set()
    if n >= 6:
        for k in range(min(2, n)):
            if not junk(q['lines'][k], q['conf'][k]): break
            rm.add(k)
        for k in range(n - 1, max(n - 3, -1), -1):
            if k in rm or not junk(q['lines'][k], q['conf'][k]): break
            rm.add(k)
    q['lines'] = [{'text': s, 'orig': s, 'removed': True, 'auto': True} if i in rm else s for i, s in enumerate(q['lines'])]
    txt = lambda x: x if isinstance(x, str) else ('' if x.get('removed') else x['text'])
    lens = [len(G(txt(s))) for s in q['lines']]
    cover = all(n < 3 for n in lens[:6]); avg = sum(q['conf']) / len(q['conf'])
    q['status'] = 'nomatch' if (cover or float(np.median(lens)) < 8 or avg < 0.55) else 'ok'
    return q

def read_book(R, pdf, name):
    doc = fitz.open(pdf); pages = []; t0 = time.time()
    for i in range(len(doc)):
        g = page_gray(doc, i)
        for im, side, split in split_spread(g):
            pages.append(read_face(R, im, i + 1, side, split, g.width, g.height))
        if (i + 1) % 10 == 0: print(f'  {name}: {i+1}/{len(doc)}쪽 ({(time.time()-t0)/(i+1):.1f}초/쪽)', flush=True)
    return {'format': 'bangakbon-ocr', 'version': 1, 'src': name, 'model': R.label,
            'made': time.strftime('%Y-%m-%d %H:%M'), 'pages': pages}

def to_text(d):
    out = []
    for q in d['pages']:
        lab = f"{q['no']}쪽" + (' ' + q['side'] if q['side'] else '')
        if q['status'] == 'empty': out.append(f'## {lab}\n(본문 없음)\n')
        elif q['status'] == 'nomatch': out.append(f'## {lab}\n(표지·빈 면으로 보임)\n')
        else: out.append(f'## {lab}\n' + '\n'.join(s if isinstance(s, str) else s['text'] for s in q['lines'] if isinstance(s, str) or not s.get('removed')) + '\n')
    return '\n'.join(out)

def get_commons(title, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 100000: return dst
    r = requests.get('https://commons.wikimedia.org/w/api.php', params={'action': 'query', 'prop': 'imageinfo', 'iiprop': 'url',
                     'format': 'json', 'titles': title}, headers=UA, timeout=60).json()
    url = list(r['query']['pages'].values())[0]['imageinfo'][0]['url'].split('?')[0]
    for _ in range(5):
        x = requests.get(url, headers=UA, timeout=300)
        if x.status_code == 200 and x.content[:4] == b'%PDF': open(dst, 'wb').write(x.content); return dst
        time.sleep(10)
    raise RuntimeError('내려받지 못함: ' + title)

def main(model_path=None):
    os.makedirs(IN, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    R = Reader(model_path or newest_model()); print('판독 모델:', R.label, '/', getattr(R, 'dev', 'onnx'))
    jobs = [(p, os.path.splitext(os.path.basename(p))[0]) for p in sorted(glob.glob(IN + '/*.pdf'))]
    ct = IN + '/commons.txt'
    if os.path.exists(ct):
        os.makedirs('/content/commons_pdf', exist_ok=True)
        for line in open(ct, encoding='utf-8'):
            t = line.strip()
            if not t or t.startswith('#'): continue
            if not t.startswith('File:'): t = 'File:' + t
            nm = re.sub(r'\.pdf$', '', t[5:], flags=re.I)
            try: jobs.append((get_commons(t, f'/content/commons_pdf/{nm}.pdf'), nm))
            except Exception as e: print('건너뜀', t, e)
    if not jobs: print('판독할 PDF가 없습니다. 드라이브', IN, '폴더에 PDF를 넣거나 commons.txt를 만들어 주세요.'); return
    for pdf, nm in jobs:
        js = f'{OUT}/{nm}.json'
        if os.path.exists(js) and json.load(open(js, encoding='utf-8')).get('model') == R.label:
            print('이미 판독함:', nm); continue
        t0 = time.time(); d = read_book(R, pdf, nm)
        json.dump(d, open(js, 'w', encoding='utf-8'), ensure_ascii=False)
        open(f'{OUT}/{nm}.txt', 'w', encoding='utf-8').write(to_text(d))
        ok = sum(q['status'] == 'ok' for q in d['pages'])
        print(f'{nm}: {len(d["pages"])}면 중 본문 {ok}면, {time.time()-t0:.0f}초 → {js}', flush=True)

if __name__ == '__main__' and not os.environ.get('BANGAKBON_NO_MAIN'):
    main()
