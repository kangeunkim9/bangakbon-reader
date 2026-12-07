# 옛한글을 익힌 ByT5가 문맥을 읽는지 따로 재 보기(Colab, 학습 없음).
# 검증용 작품 정답(학습·언어 모델·ByT5 말뭉치에 모두 넣지 않은 글)에서 음절 하나를 가리고,
# 진짜 음절과 헷갈리기 쉬운 음절들(자모 하나만 다른 음절) 가운데 어느 것이 맞는지 고르게 한다.
#   7-gram   : 채점용 자모 7-gram(검증 작품 뺀 판)으로 그 행 전체 확률을 비교(앞 자모 6개만 봄)
#   ByT5 좁게: 가린 음절 앞뒤 3음절만 보여 줌
#   ByT5 행  : 그 행 전체
#   ByT5 넓게: 앞 3행 + 그 행 + 뒤 3행
# 넓게 볼수록 더 잘 맞히면 문맥을 쓰는 것이고, 7-gram보다 잘 맞히면 판독 보정에 쓸 여지가 있다.
# 쓰는 법: !pip -q install transformers==4.46.3 ; exec(requests.get(RAW + 'training/probes/t5_context_probe.py').text)
#   PR_N(기본 3000): 가릴 자리 수, PR_T5: ByT5 모델 폴더
import os, re, glob, json, gzip, math, random, collections, unicodedata, time
import numpy as np, torch
try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception: pass
ROOT = '/content/drive/MyDrive/방각본_판독기'
PR_N = globals().get('PR_N', 3000)
PR_T5 = globals().get('PR_T5', ROOT + '/1_모델/byt5_oldkor/model')
nfc = lambda s: unicodedata.normalize('NFC', s); random.seed(0)
WORKS = {'경판': [5, 6, 7, 9, 11, 13, 32, 39, 44, 30, 12, 33, 43, 37, 40, 18, 8], '완판': [15, 35, 36, 25], '필사본': [110, 117, 149, 150, 96, 23]}

# ---- 정답 읽기(eval_book.py와 같음) ----
def gt_raw(gf):
    b = open(gf, 'rb').read()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'): gt = b.decode('utf-16', errors='ignore')
    elif b[:3] == b'\xef\xbb\xbf': gt = b[3:].decode('utf-8', errors='ignore')
    else:
        try: gt = b.decode('utf-8')
        except UnicodeDecodeError: gt = b.decode('cp949', errors='ignore')
    if re.search('[-]', gt):
        try: import hypua2jamo
        except ImportError: os.system('pip -q install hypua2jamo'); import hypua2jamo
        gt = hypua2jamo.translate(gt, composed=True)
    gt = re.sub(r'<(title|name|edition|indo|note|date|extent|head|author|publisher)\b[^>]*>.*?</\1>', ' ', gt, flags=re.S)
    gt = re.sub(r'\[note\].*?\[/note\]', ' ', gt, flags=re.S)
    gt = re.sub(r'<teiHeader>.*?</teiHeader>', ' ', gt, flags=re.S)
    return nfc(re.sub(r'<[^>]*>', ' ', gt))
def find_work(n):
    V = glob.glob(ROOT + '/8_*')[0]
    c = [d for d in glob.glob(V + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    return c[0] if c else None
SYL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|[가-힣]')
GC = re.compile('[ᄀ-ᅟꥠ-ꥼ]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|[가-힣][ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
docs = []   # (묶음, 작품, [행...]) 행은 띄어쓰기 없앤 한 줄
for grp, ns in WORKS.items():
    for n in ns:
        w = find_work(n)
        if not w: continue
        fs = sorted(f for f in os.listdir(w) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f)))
        lines = []
        for f in fs:
            for l in gt_raw(os.path.join(w, f)).split('\n'):
                l = re.sub(r'\s+', '', l)
                if len(SYL.findall(l)) >= 8: lines.append(l)
        if lines: docs.append((grp, nfc(os.path.basename(w)), lines))
print('작품', len(docs), '행', sum(len(d[2]) for d in docs), flush=True)

# ---- 헷갈리기 쉬운 음절: 자모(첫소리·가운데소리·끝소리) 하나만 다른 음절, 검증 글에 실제로 나오는 것 ----
def parts(s):
    d = unicodedata.normalize('NFD', s); L = re.match('[ᄀ-ᅟꥠ-ꥼ]+', d); r = d[L.end():] if L else d
    V = re.match('[ᅠ-ᆧힰ-ퟆ]+', r); T = r[V.end():] if V else r
    return (L.group() if L else '', V.group() if V else '', T)
freq = collections.Counter(s for _, _, ls in docs for l in ls for s in SYL.findall(l))
vocab = [s for s, c in freq.items() if c >= 3]; P = {s: parts(s) for s in vocab}
byk = [collections.defaultdict(list) for _ in range(3)]
for s, (l, v, t) in P.items():
    byk[0][(v, t)].append(s); byk[1][(l, t)].append(s); byk[2][(l, v)].append(s)
def confusers(s, k=10):
    if s not in P: return []
    l, v, t = P[s]; c = set(byk[0][(v, t)] + byk[1][(l, t)] + byk[2][(l, v)]) - {s}
    c = sorted(c, key=lambda x: -freq[x])[:k]; return c

# ---- 가릴 자리 뽑기 ----
items = []
cand_lines = [(gi, li) for gi, d in enumerate(docs) for li in range(len(d[2]))]
random.shuffle(cand_lines)
for gi, li in cand_lines:
    if len(items) >= PR_N: break
    line = docs[gi][2][li]; g = GC.findall(line); idx = [i for i, x in enumerate(g) if SYL.fullmatch(x)]
    if len(idx) < 8: continue
    i = random.choice(idx[2:-2]); cs = confusers(g[i])
    if len(cs) < 3: continue
    items.append((gi, li, i, g[i], cs))
print('가린 자리', len(items), flush=True)

# ---- 7-gram(채점용, 검증 작품 뺀 판) ----
LMJ = json.loads(gzip.decompress(open(ROOT + '/4_말뭉치_비공개/lm7_eval.gz', 'rb').read()))
CTX, VV, N = LMJ['ctx'], LMJ['V'], LMJ['N']; MEMO = {}
def lmp(h, c):
    key = (h, c)
    if key in MEMO: return MEMO[key]
    e = CTX.get(h)
    if h == '': v = ((e[2].get(c, 0) if e else 0) + (e[1] if e else 1) / VV) / ((e[0] + e[1]) if e else 1)
    else:
        lo = lmp(h[1:], c); v = lo if (not e or e[0] == 0) else (e[2].get(c, 0) + e[1] * lo) / (e[0] + e[1])
    if len(MEMO) > 3000000: MEMO.clear()
    MEMO[key] = v; return v
def lm_line(text):
    s = '^' * (N - 1); tot = 0.0
    for c in unicodedata.normalize('NFD', text):
        if not ('ᄀ' <= c <= 'ᇿ' or 'ꥠ' <= c <= '꥿' or 'ힰ' <= c <= '퟿'): s = '^' * (N - 1); continue
        tot += math.log(max(lmp(s[-(N - 1):], c), 1e-12)); s += c
    return tot

# ---- ByT5 ----
from transformers import T5ForConditionalGeneration
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
T5 = T5ForConditionalGeneration.from_pretrained(PR_T5).to(DEV).eval()
enc = lambda t: [b + 3 for b in t.encode('utf-8')]
@torch.no_grad()
def t5_score(left, right, cands):
    x = torch.tensor([enc(left)[-480:] + [259] + enc(right)[:480] + [1]] * len(cands), device=DEV)
    ys = [[259] + enc(c) + [1] for c in cands]; T = max(map(len, ys))
    y = torch.full((len(ys), T), -100, dtype=torch.long, device=DEV)
    for k, t in enumerate(ys): y[k, :len(t)] = torch.tensor(t)
    lo = T5(input_ids=x, labels=y).logits.float().log_softmax(-1)
    lp = lo.gather(-1, y.clamp_min(0)[..., None])[..., 0] * (y != -100)
    return lp.sum(-1).tolist()

R = collections.defaultdict(lambda: collections.Counter()); t0 = time.time()
for n, (gi, li, i, true, cs) in enumerate(items):
    grp, _, lines = docs[gi]; g = GC.findall(lines[li]); cands = [true] + cs
    sc = {}
    sc['7-gram'] = [lm_line(''.join(g[:i]) + c + ''.join(g[i + 1:])) for c in cands]
    sc['ByT5 좁게(앞뒤 3음절)'] = t5_score(''.join(g[max(0, i - 3):i]), ''.join(g[i + 1:i + 4]), cands)
    sc['ByT5 행'] = t5_score(''.join(g[:i]), ''.join(g[i + 1:]), cands)
    sc['ByT5 넓게(앞뒤 3행)'] = t5_score('\n'.join(lines[max(0, li - 3):li] + [''.join(g[:i])]), '\n'.join([''.join(g[i + 1:])] + lines[li + 1:li + 4]), cands)
    for k, v in sc.items():
        best = int(np.argmax(v)); R[k][grp + '_맞힘'] += best == 0; R[k]['전체_맞힘'] += best == 0
    for k in ('전체', grp): R['_수'][k] += 1
    if (n + 1) % 250 == 0:   # 런타임이 끊겨도 남도록 중간 결과도 찍는다
        print(n + 1, int(time.time() - t0), '초  ' + '  '.join(f"{k} {100 * R[k]['전체_맞힘'] / R['_수']['전체']:.1f}%" for k in sc), flush=True)

print(f'\n가린 음절 하나를, 자모 하나만 다른 헷갈리는 음절들(평균 {np.mean([len(x[4]) for x in items]):.1f}개)과 진짜 가운데서 고른 정확도')
cols = ['전체'] + list(WORKS)
print(f"{'':22}" + ''.join(f'{c:>10}' for c in cols))
print(f"{'(자리 수)':22}" + ''.join(f"{R['_수'][c]:>10}" for c in cols))
OUT = {}
for k in ['7-gram', 'ByT5 좁게(앞뒤 3음절)', 'ByT5 행', 'ByT5 넓게(앞뒤 3행)']:
    OUT[k] = {c: round(100 * R[k][c + '_맞힘'] / max(1, R['_수'][c]), 1) for c in cols}
    print(f'{k:22}' + ''.join(f'{OUT[k][c]:>9.1f}%' for c in cols))
import datetime
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/byt5_문맥시험_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'자리': dict(R['_수']), '정확도': OUT, '모델': PR_T5}, open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
