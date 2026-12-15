# 검증 세트로 판독 모델 두 개를 나란히 채점하는 스크립트(Colab). 학습은 하지 않는다.
# 쓰는 법(셀): EV_A='p4'; EV_B='p5'; exec(requests.get(RAW + 'training/eval_set.py').text)
#   EV_PAGES(기본 12): 작품마다 고르게 뽑아 읽을 원문 면(사진·PDF 쪽) 수. 표지·끝 면은 빼고 고른다.
# 하는 일
#   1) 드라이브 '8_검증용_작품' 아래에서 아래 WORKS 번호의 작품 폴더를 찾는다(완성본·보완 필요 어디든).
#   2) 뽑은 면을 사이트와 같은 방식으로 나누고(펼친 면 나누기, 행 나누기. 필사본은 행 찾기 모델) 두 모델로 똑같은 행 그림을 읽는다.
#      EV_AB=[(0.1, 0.3), ...]이면 둘째 모델을 그 세기들로도 읽는다. EV_GROUPS=['필사본']처럼 묶음을 고를 수 있다.
#      EV_LM(기본 True)이면 사이트 기본 언어 모델 보정(0.3, 1.0)을 켠 판독도 함께 채점한다.
#      표지·빈 면 거르기와 가장자리 잡행 빼기는 첫 모델(EV_A)의 판독으로 정하고 두 모델에 똑같이 쓴다.
#   3) 면마다 판독문이 작품 정답 어디에 해당하는지 찾아(앞뒤가 자유로운 편집 거리 정렬) 그 구간과 글자 오류율을 잰다.
#      구간은 첫 모델로 정하고, 두 모델 모두 같은 구간과 비교한다. 첫 모델 오류율이 40%를 넘는 면은 정답에 없는 면으로 보고 뺀다.
#   4) 작품별, 묶음별(경판·완판·필사본) 오류율을 찍고 '기록/검증세트_<A>_<B>.json'과 .tsv로 남긴다.
# 채점은 eval_book.py와 같이 한글 글자(옛한글 포함)만 센다. 정답 문장은 저장소에 올리지 않는다.
# ByT5로 후보 고르기(12월 6일): EV_T5='/content/drive/MyDrive/방각본_판독기/1_모델/byt5_oldkor/model'이면
#   언어 모델 빔 탐색의 후보 10개를 옛한글을 익힌 ByT5에 보여 주고, 후보끼리 다른 부분을 가린 채 그 자리에 무엇이 오기 쉬운지
#   (ByT5가 배운 '가린 곳 맞히기' 그대로)를 점수로 받아 빔 점수에 더한다(세기 EV_T5G). 앞 행 판독을 앞 문맥으로 함께 준다.
#   이때 보정 세기는 사이트와 같이 묶음마다 다르게(경판 0.3·1.0, 완판 0.1·0.3, 필사본 0.2·0.6) 쓴다.
import os, re, json, time, glob, collections, unicodedata, requests
import numpy as np
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
EV_A = globals().get('EV_A', 'p4'); EV_B = globals().get('EV_B', 'p5'); EV_PAGES = globals().get('EV_PAGES', 12); EV_LM = globals().get('EV_LM', True)
# EV_AB: 둘째 모델(EV_B)만 언어 모델 세기를 여러 값으로 읽어 본다. [(alpha, beta), ...]
EV_AB = globals().get('EV_AB', [])
# EV_SEG: 필사본 행 나누기. 'site'(기본)는 판독기와 같은 행 찾기 모델(NDLOCR-Lite), 'rule'은 예전처럼 규칙(먹 분포)으로 나눈다
EV_SEG = globals().get('EV_SEG', 'site')
EV_T5 = globals().get('EV_T5', ''); EV_T5G = globals().get('EV_T5G', [0.3, 0.6, 1.0])
# EV_T5D: 가린 자리에 들어갈 글의 바이트마다 더하는 덤(짧은 후보만 고르는 치우침을 막으려고). [0]이면 덤 없음
EV_T5D = globals().get('EV_T5D', [0]); T5K = [(g, d) for g in EV_T5G for d in EV_T5D]
t5key = lambda g, d: f'{EV_A}+LM+T5_{g}' + (f'_d{d}' if d else '')
SITE_AB = {'경판': (0.3, 1.0), '완판': (0.1, 0.3), '필사본': (0.2, 0.6)}; CUR_AB = [(0.3, 1.0)]
KEYS = [EV_A, EV_B] + ([EV_A + '+LM', EV_B + '+LM'] if EV_LM else []) + [f'{EV_B}+a{a}b{b}' for a, b in EV_AB]
if EV_T5:
    EV_B = EV_A; EV_LM = True
    KEYS = [EV_A, EV_A + '+LM'] + [t5key(g, d) for g, d in T5K]

# 묶음별 작품 번호(검증용_작품_목록 시트의 폴더 번호). 학습에 쓴 판본은 넣지 않는다.
WORKS = {
    '경판': [5, 6, 7, 9, 11, 13, 32, 39, 44, 30, 12, 33, 37, 40, 18, 8],
    # 43 쌍주기연은 2026-12-15에 뺐다: 원문(국중 CNTS-00047982698)은 16장본으로 KOHICO 학습 자료(w07)와 같은 사진이고,
    # 검증 정답은 33장본(고소설판각본전집4) 전사라 원문과 판이 다르다.
    '완판': [15, 35, 36, 25],
    '필사본': [110, 117, 149, 150, 96, 23, 135, 20, 27, 28],   # 135 한조삼성기봉·20 심청전(국중 23장본, 필사본)은 2026-12-13에 더함
    # 27 심청전·28 정수경전(하버드대 필사본, 흘림)은 2026-12-15에 학습 자료(작품_원문정답)에서 옮겨 더함. 사이트 모델 p7은 이 둘을 학습하지 않았다
}
if 'EV_GROUPS' in globals(): WORKS = {g: WORKS[g] for g in EV_GROUPS}

_src = requests.get(RAWG + 'training/eval_book.py', timeout=60).text
_src = _src[:_src.index('# ---- 완성본 한꺼번에 ----')]
def _load(tag):
    E = {'__name__': 'evset_' + tag}
    exec(_src.replace("'/1_모델/svtrv2_model_p1.pt'", f"'/1_모델/svtrv2_model_{tag}.pt'"), E)
    return E
EA = _load(EV_A); EB = EA if EV_B == EV_A else _load(EV_B)   # 같은 모델이면 한 번만 올린다(메모리 적은 런타임)
# EV_LMFILE: 채점에만 쓰는 언어 모델(검증 작품을 뺀 판). 기본은 드라이브 4_말뭉치_비공개/lm7_eval.gz, 없으면 사이트 언어 모델
# 필사본 보정 점수는 검증 작품을 뺀 필사본 언어 모델로 따로 잰다: EV_GROUPS=['필사본']; EV_LMFILE=ROOT+'/4_말뭉치_비공개/lm7_pilsa_eval_1215.gz'
#   (build_lm_pilsa.py로 만든 것. 검증 작품을 새로 정하면 다시 만든다. 2026-12-15)
# EV_LMFILE=''이면 사이트 언어 모델(lm7.gz.wasm, 검증 작품 일부가 들어 있음)을 그대로 쓴다
EV_LMFILE = globals().get('EV_LMFILE', ROOT + '/4_말뭉치_비공개/lm7_eval.gz')
if EV_LMFILE and os.path.exists(EV_LMFILE):
    import gzip
    _lm = json.loads(gzip.decompress(open(EV_LMFILE, 'rb').read()))
    for _E in (EA, EB):
        _E['G']['CTX'], _E['G']['V'], _E['G']['N'] = _lm['ctx'], _lm['V'], _lm['N']; _E['G']['MEMO'].clear()
    print('채점용 언어 모델:', EV_LMFILE, len(_lm['ctx']), flush=True)
else:
    print('채점용 언어 모델: 사이트 것(lm7.gz.wasm)', flush=True)
B, torch, DEV, Lv, toks = EA['B'], EA['torch'], EA['DEV'], EA['Lv'], EA['toks']
if EV_T5:
    # 빔 탐색 후보 여러 개(사이트 빔과 같은 계산, 마지막에 하나가 아니라 위에서부터 Bw개)
    exec('''
def nbest(lp, alpha=0.3, beta=1.0, Bw=10):
    beams = {'': [0.0, NEG]}
    for t in range(lp.shape[0]):
        row = lp[t]; cand = np.nonzero(row[1:] > THR)[0] + 1; nb = {}
        def get(k):
            e = nb.get(k)
            if e is None: e = nb[k] = [NEG, NEG]
            return e
        for pre, (pb, pn) in beams.items():
            tot = lse(pb, pn); e = get(pre); e[0] = lse(e[0], tot + float(row[0])); last = pre[-1] if pre else None
            ctx = (PAD + pre)[-(N - 1):]
            for i in cand:
                ch = CH[i - 1]; lc = float(row[i])
                if ch == last:
                    e = get(pre); e[1] = lse(e[1], pn + lc)
                    if pb > NEG:
                        f = get(pre + ch); f[1] = lse(f[1], pb + lc + alpha * math.log(lmp(ctx, ch)) + beta)
                else:
                    f = get(pre + ch); f[1] = lse(f[1], tot + lc + alpha * math.log(lmp(ctx, ch)) + beta)
        beams = dict(sorted(nb.items(), key=lambda kv: -lse(*kv[1]))[:Bw])
    out = {}
    for pre, sc in sorted(beams.items(), key=lambda kv: -lse(*kv[1])):
        t = unicodedata.normalize('NFC', pre)
        if t not in out: out[t] = lse(*sc)
    return list(out.items())
''', EA['G'])
    from transformers import T5ForConditionalGeneration
    T5 = T5ForConditionalGeneration.from_pretrained(EV_T5).to(DEV).eval()
    if DEV == 'cuda': T5 = T5.half()
    GC = re.compile('[\u1100-\u115f\ua960-\ua97c]+[\u1160-\u11a7\ud7b0-\ud7c6]+[\u11a8-\u11ff\ud7cb-\ud7fb]*|[\uac00-\ud7a3][\u11a8-\u11ff\ud7cb-\ud7fb]*|.', re.S)
    enc = lambda t: [b + 3 for b in t.encode('utf-8')]
    print('ByT5 후보 고르기:', EV_T5, '세기', EV_T5G, flush=True)
    @torch.no_grad()
    def t5_scores(texts, left):
        """후보들이 서로 다른 부분(공통 앞·뒤를 뺀 가운데)을 가리고, 그 자리에 각 후보의 글이 올 로그 확률"""
        g = [GC.findall(t) for t in texts]; p = 0
        while all(len(x) > p for x in g) and all(x[p] == g[0][p] for x in g): p += 1
        q = 0
        while all(len(x) - q > p for x in g) and all(x[len(x) - 1 - q] == g[0][len(g[0]) - 1 - q] for x in g): q += 1
        pre = ''.join(g[0][:p]); suf = ''.join(g[0][len(g[0]) - q:]) if q else ''
        mids = [''.join(x[p:len(x) - q]) for x in g]
        lb = enc(left[-150:] + '\n') if left else []
        x = torch.tensor([lb + enc(pre) + [259] + enc(suf) + [1]] * len(texts), device=DEV)
        ys = [[259] + enc(m) + [1] for m in mids]; T = max(map(len, ys))
        y = torch.full((len(ys), T), -100, dtype=torch.long, device=DEV)
        for i, t in enumerate(ys): y[i, :len(t)] = torch.tensor(t)
        lo = T5(input_ids=x, labels=y).logits.float().log_softmax(-1)
        yy = y.clamp_min(0); lp = lo.gather(-1, yy[..., None])[..., 0] * (y != -100)
        return lp.sum(-1).tolist(), [len(m.encode('utf-8')) for m in mids]
junk = EA['junk']

def run_model(E, crops):
    out = []
    with torch.no_grad():
        for cr in crops:
            pr = E['svm'](torch.from_numpy(E['prep_s'](cr))[None].to(DEV)).float()[0]
            lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy()
            k = lp.argmax(-1); m = lp.max(-1)
            out.append((E['greedy'](lp), float(np.exp(m[k > 0]).mean()) if (k > 0).any() else 0.0, lp))
    return out

# ---- 협주(두 줄 잔글씨): 판독기 readNotes(page.src.html)와 같게 행 안에서 협주 구간을 찾아 오른쪽 줄·왼쪽 줄을 따로 읽는다 ----
# 갈라 읽은 확신도가 통째로 읽은 것보다 높고 두 줄 다 2글자 넘게 읽힐 때만 협주로 본다. 판독기와 같이 협주 앞뒤 본문이 0.4 w0보다 짧으면 버린다.
# 다른 점: 판독기는 협주가 세 번째 줄로 넘쳐 왼쪽 행에 끼어 든 것(noteStrip)도 떼어 붙이는데 여기서는 아직 하지 않는다.
# 갈라 읽을지는 첫 모델(EV_A)로 정하고, 두 모델 다 같은 조각을 읽는다. EV_NOTES=False면 예전처럼 행을 통째로 읽는다.
EV_NOTES = globals().get('EV_NOTES', True)
def _read1(E, cr):
    with torch.no_grad():
        pr = E['svm'](torch.from_numpy(E['prep_s'](cr))[None].to(DEV)).float()[0]
    lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy(); k = lp.argmax(-1); n = int((k > 0).sum())
    return E['greedy'](lp), (float(np.exp(lp.max(-1)[k > 0]).mean()) if n else 0.0), n, lp

def note_parts(im, box, w0, top):
    """행 상자 하나 → 협주로 갈라 읽을 조각 그림들(본문, 협주 오른쪽 줄, 왼쪽 줄 …) 또는 None, 그리고 찾은 구간(다음 행 topNote 판정용)"""
    try: spans = B['note_spans'](im, box, w0)
    except Exception: return None, []
    if top and not (spans and spans[0][0] < 0.5 * w0):   # 앞 행에서 넘어온 협주
        try:
            t = B['note_spans'](im, box, w0, True)
            if t and not any(q[0] < t[0][1] for q in spans): spans = [t[0]] + spans
        except Exception: pass
    if not spans: return None, spans
    x0, y0, x1, y1 = box; cr = lambda a, c, t, b: im.crop((max(0, a), t, max(a + 2, c), b))
    keep = []
    for s_, e_, xv in spans:
        R = _read1(EA, cr(x0 + xv + 3, x1, y0 + s_, y0 + e_)); L = _read1(EA, cr(x0, x0 + xv - 3, y0 + s_, y0 + e_)); W = _read1(EA, cr(x0, x1, y0 + s_, y0 + e_))
        split = (R[1] * R[2] + L[1] * L[2]) / max(1, R[2] + L[2])
        if R[0] and L[0] and R[2] >= 2 and L[2] >= 2 and split > W[1]: keep.append((s_, e_, xv))
    if not keep: return None, spans
    parts, yy = [], 0
    for s_, e_, xv in keep:
        if s_ - yy > 0.4 * w0: parts.append(cr(x0, x1, y0 + yy, y0 + s_))
        parts += [cr(x0 + xv + 3, x1, y0 + s_, y0 + e_), cr(x0, x0 + xv - 3, y0 + s_, y0 + e_)]; yy = e_
    if (y1 - y0) - yy > 0.4 * w0: parts.append(cr(x0, x1, y0 + yy, y1))
    return parts, spans

def read_lines_notes(E, crops, plans):
    """plans[k]가 있으면 그 조각들을 읽어 이어 붙인다. 돌려주는 것: 행마다 (글, 확신도, lp). lp는 조각들의 확률을 빈칸 한 칸을 사이에 두고 이어 붙인 것(보정 빔이 그대로 씀)"""
    out = []
    for k, cr in enumerate(crops):
        if plans and plans[k]:
            rs = [_read1(E, p) for p in plans[k]]; n = sum(r[2] for r in rs)
            out.append((''.join(r[0] for r in rs), sum(r[1] * r[2] for r in rs) / max(1, n), cat_lp([r[3] for r in rs])))
        else:
            g, c, _, lp = _read1(E, cr); out.append((g, c, lp))
    return out
def cat_lp(lps):
    sep = np.full((1, lps[0].shape[1]), -30.0, lps[0].dtype); sep[0, 0] = 0.0   # 빈칸(0번)만 확실한 한 칸: 앞 조각 끝 글자와 뒤 조각 첫 글자가 같아도 합쳐지지 않게
    return np.concatenate(sum(([lp, sep] for lp in lps), [])[:-1], 0)
NOTE_N = [0, 0]   # (협주로 갈라 읽은 행 수, 본 행 수)

def face_texts(im, crops=None):
    """면 하나 → (A 판독 행들, B 판독 행들) 또는 None(표지·빈 면). 거르는 규칙은 eval_book.read_book과 같다.
    crops를 주면(필사본: 판독기와 같은 행 찾기 모델로 자른 행) 그것을 쓰고, 아니면 규칙으로 나눈다."""
    if crops is None:
        try: t, bt, cols = B['segment'](im)[:3]
        except Exception: return None
        crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
    if len(crops) < 6: return None
    plans = None
    if EV_NOTES and getattr(crops, 'boxes', None):
        plans, top = [], False
        for k, bx in enumerate(crops.boxes):
            pp, sp = note_parts(im, bx, crops.w0, top); plans.append(pp)
            top = any((bx[3] - bx[1]) - e_ < 0.5 * crops.w0 for _, e_, _ in sp)
        NOTE_N[0] += sum(1 for p in plans if p); NOTE_N[1] += len(plans)
    if plans and any(plans):
        ra = read_lines_notes(EA, crops, plans)
    else:
        ra = run_model(EA, crops)
    txt = [x[0] for x in ra]; conf = [x[1] for x in ra]
    nn, rm = len(txt), set()
    for k in range(min(2, nn)):
        if not junk(txt[k], conf[k]): break
        rm.add(k)
    for k in range(nn - 1, max(nn - 3, -1), -1):
        if k in rm or not junk(txt[k], conf[k]): break
        rm.add(k)
    keep = [k for k in range(nn) if k not in rm]
    lens = [len(B['G'](txt[k])) for k in keep]
    if not keep or all(x < 3 for x in lens[:6]) or float(np.median(lens)) < 8 or np.mean(conf) < 0.55: return None
    rb = read_lines_notes(EB, [crops[k] for k in keep], [plans[k] for k in keep] if plans else None) if EB is not EA else [ra[k] for k in keep]
    out = {EV_A: [txt[k] for k in keep], EV_B: [x[0] for x in rb]}
    if EV_T5:   # 사이트 보정(묶음별 세기) 후보 10개 → ByT5 점수를 더해 고르기
        al, be = CUR_AB[0]; base = []; picks = {k: [] for k in T5K}; left = ''
        for x in rb:
            cs = EA['G']['nbest'](x[2], al, be)
            base.append(cs[0][0])
            if len(cs) > 1:
                ts, nb = t5_scores([c for c, _ in cs], left)
                for g, d in T5K: picks[(g, d)].append(max(zip(cs, ts, nb), key=lambda z: z[0][1] + g * (z[1] + d * z[2]))[0][0])
            else:
                for k in T5K: picks[k].append(cs[0][0] if cs else '')
            left = cs[0][0] if cs else ''
        out[EV_A + '+LM'] = base
        for g, d in T5K: out[t5key(g, d)] = picks[(g, d)]
        return out
    if EV_LM:   # 사이트 기본 보정(0.3, 1.0)과 같은 빔 탐색
        out[EV_A + '+LM'] = [EA['beam'](ra[k][2]) for k in keep]; out[EV_B + '+LM'] = [EB['beam'](x[2]) for x in rb]
    for al, be in EV_AB: out[f'{EV_B}+a{al}b{be}'] = [EB['beam'](x[2], al, be) for x in rb]
    return out

def locate(O, Gi):
    """O(판독 글자 번호 목록)가 정답 Gi(글자 번호 배열) 어디에 가장 잘 맞는지: 앞뒤가 자유로운 편집 거리. (시작, 끝, 거리)"""
    m = len(Gi); idx = np.arange(m + 1)
    D = np.zeros(m + 1, np.int64); S = idx.copy()          # S: 그 칸까지 온 정렬이 정답 어디에서 시작했는지
    for o in O:
        sub = D[:-1] + (Gi != o); dl = D[1:] + 1
        T = np.empty(m + 1, np.int64); TS = np.empty(m + 1, np.int64)
        T[0] = D[0] + 1; TS[0] = S[0]
        pick = sub <= dl
        T[1:] = np.where(pick, sub, dl); TS[1:] = np.where(pick, S[:-1], S[1:])
        v = T - idx; mn = np.minimum.accumulate(v)                # 같은 행 안의 삽입(정답 글자 건너뛰기)
        pos = np.maximum.accumulate(np.where(v == mn, idx, 0))
        D = mn + idx; S = TS[pos]
    e = int(np.argmin(D)); return int(S[e]), e, int(D[e])

def find_work(n):
    V = glob.glob(ROOT + '/8_*')[0]
    c = [d for d in glob.glob(V + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    return c[0] if c else None

def gt_files(work):
    fs = [os.path.join(work, f) for f in os.listdir(work) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))]
    return sorted(fs, key=EA['natkey'])

def eval_work(n, group):
    work = find_work(n); CUR_AB[0] = SITE_AB.get(group, (0.3, 1.0))
    if not work: print(f'[{n}] 폴더를 못 찾음', flush=True); return None
    name = nfc(os.path.basename(work)); pilsa = group == '필사본'
    GT = toks(EA['read_gt'](gt_files(work)))
    vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work)
    inner = P[1:-1] if len(P) > 4 else P
    pick = sorted({round(i * (len(inner) - 1) / max(1, EV_PAGES - 1)) for i in range(EV_PAGES)}) if len(inner) > EV_PAGES else range(len(inner))
    split = B['split_spread_paper'] if pilsa else B['split_spread']
    rows, t0 = [], time.time()
    for i in pick:
        pname, opener = inner[i]
        try: g = opener()
        except Exception as ex: print('  못 읽은 면', pname, ex, flush=True); continue
        faces = B['pilsa_faces'](g) if pilsa and EV_SEG == 'site' else [(B['norm_width'](im), side, None) for im, side, _ in split(g)]
        for im, side, crops in faces:
            r = face_texts(im, crops)
            if not r: continue
            T = {k: [x for s in v for x in toks(s)] for k, v in r.items()}; A = T[EV_A]
            if len(A) < 20: continue
            s, e, d = locate([vocab.get(x, -1) for x in A], Gi)
            ref = GT[s:e]; L = max(1, len(ref))
            row = {'면': pname + (' ' + side if side else ''), '정답 글자': len(ref)}
            for k in KEYS: row[k] = Lv.distance(T[k], ref)
            row['정답에 없음'] = row[EV_A] / L > 0.4; rows.append(row)
    ok = [r for r in rows if not r['정답에 없음']]
    n_ref = sum(r['정답 글자'] for r in ok)
    res = {'번호': n, '작품': name, '묶음': group, '읽은 면': len(rows), '채점 면': len(ok), '정답 글자': n_ref,
           **{k: round(100 * sum(r[k] for r in ok) / max(1, n_ref), 2) for k in KEYS},
           '뺀 면': [r['면'] for r in rows if r['정답에 없음']], '면별': rows, '걸린 초': round(time.time() - t0)}
    print(f'[{group}] {name}: 면 {len(ok)}/{len(rows)}, 정답 {n_ref}자  ' + '  '.join(f'{k} {res[k]:.2f}%' for k in KEYS) + f'  ({res["걸린 초"]}초)', flush=True)
    return res

if True:   # 셀에서 exec로 바로 돈다
    R = []
    for grp, ns in WORKS.items():
        for n in ns:
            try:
                r = eval_work(n, grp)
                if r: R.append(r)
            except Exception as ex:
                print(f'[{n}] 실패: {ex}', flush=True)
    if EV_NOTES and NOTE_N[1]: print(f'\n협주로 갈라 읽은 행: {NOTE_N[0]} / 필사본 행 {NOTE_N[1]} (판독기와 같은 협주 찾기. EV_NOTES=False면 끔)')
    print('\n[묶음별 글자 오류율] 글자 가중 / 작품 평균 / 작품별로 첫 모델보다 나은 작품 수')
    SUM = {}
    for grp in WORKS:
        rs = [r for r in R if r['묶음'] == grp and r['정답 글자'] > 0 and r[EV_A] < 15]   # 정답 판본이 어긋난 작품(15% 넘음)은 묶음 합계에서 뺀다
        if not rs: continue
        tot = sum(r['정답 글자'] for r in rs)
        SUM[grp] = {'작품 수': len(rs), '채점 글자': tot, '뺀 작품': [r['작품'] for r in R if r['묶음'] == grp and r[EV_A] >= 15]}
        for k in KEYS:
            SUM[grp][k] = {'글자 가중': round(sum(r[k] * r['정답 글자'] for r in rs) / tot, 2), '작품 평균': round(sum(r[k] for r in rs) / len(rs), 2)}
        print(f'  {grp} ({len(rs)}작품, {tot}자)', flush=True)
        for k in KEYS:
            ref = EV_A + '+LM' if (k.endswith('+LM') or '+T5_' in k) else (EV_B if '+a' in k else EV_A)
            win = sum(r[k] < r[ref] for r in rs); lose = sum(r[k] > r[ref] for r in rs)
            print(f'    {k:8s} {SUM[grp][k]["글자 가중"]:6.2f}%  {SUM[grp][k]["작품 평균"]:6.2f}%' + (f'   {ref}보다 나음 {win} / 못함 {lose}' if k != ref else ''), flush=True)
    os.makedirs(ROOT + '/기록', exist_ok=True)
    out = ROOT + f'/기록/검증세트_{EV_A}_{EV_B}' + ('_LM' if EV_LM else '') + ('시험용' if EV_LM and EV_LMFILE and os.path.exists(EV_LMFILE) else '') + ('_세기' if EV_AB else '') + ('_ByT5' if EV_T5 else '')
    json.dump({'모델': KEYS, '작품마다 뽑은 면': EV_PAGES, '묶음': SUM, '작품': R}, open(out + '.json', 'w'), ensure_ascii=False, indent=1)
    with open(out + '.tsv', 'w', encoding='utf-8') as f:
        f.write('묶음\t번호\t작품\t채점 면\t뺀 면\t정답 글자\t' + '\t'.join(KEYS) + '\n')
        for r in R: f.write(f"{r['묶음']}\t{r['번호']}\t{r['작품']}\t{r['채점 면']}\t{len(r['뺀 면'])}\t{r['정답 글자']}\t" + '\t'.join(str(r[k]) for k in KEYS) + '\n')
    print('저장', out + '.json / .tsv', flush=True)
