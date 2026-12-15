# 판독기에서 고쳐 보낸 면(드라이브 7_보내준_면)의 띄어쓰기를 모아 시험·학습 자료로 만들고,
# 지금 띄어쓰기가 실제 판독문에서 몇 점인지 잰다(Colab, CPU로 충분).
#   - 쓰는 면: 이용자가 띄어쓰기를 확인한 면(spChecked)만. 같은 면을 여러 번 보냈으면 마지막 것만.
#   - 검증 작품과 같은 판의 면은 뺀다(training/inbox_filter.py).
#   - 책(src) 단위로 약 20%를 시험용으로 떼고(책 이름으로 정해 늘 같게), 나머지는 학습용.
#   - 잰 값
#     A 판독기가 실제로 낸 띄어쓰기(spacedAuto, 앞 면 맞추기 포함) ↔ 사람이 고친 띄어쓰기(spaced)
#     B 지금 사이트 모델에 판독문(고치기 전 글자) 그대로 넣기
#     C 지금 사이트 모델에 사람이 고친 글자 넣기(글자 오류 없는 경우)
#     A·B는 글자가 다르니 공백을 뺀 두 글을 맞대어 같은 글자 자리만 채점한다.
# 결과: 4_말뭉치_비공개/띄어쓰기/sp_inbox_train.txt.gz, sp_inbox_test.txt.gz(저장소에 넣지 않음),
#       기록/보낸면_띄어쓰기_<날짜시각>.json
# 쓰는 법: from google.colab import drive; drive.mount('/content/drive')
#          import requests; exec(requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/probes/inbox_spacing.py').text)
import os, re, glob, gzip, json, time, zlib, difflib, unicodedata, collections
import numpy as np, requests

ROOT = globals().get('ROOT', '/content/drive/MyDrive/방각본_판독기')
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
SPD = ROOT + '/4_말뭉치_비공개/띄어쓰기/'
TEST_SHARE = globals().get('TEST_SHARE', 0.2)
exec(requests.get(RAWG + 'training/inbox_filter.py', timeout=60).text)   # why_excluded

CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
PUNCT = re.compile(r'[.,?!:;·…\-]')
def prep(line):
    line = PUNCT.sub(' ', unicodedata.normalize('NFC', line)); line = re.sub(r'\s+', ' ', line).strip()
    toks, lab = [], []
    for g in CL.findall(line):
        if g == ' ':
            if lab: lab[-1] = 1
        else: toks.append(g); lab.append(0)
    if lab: lab[-1] = 1
    return toks, lab
def labels_from(toks, out):
    cps = ''.join(toks); ends = set(); n = 0; pos2tok = []
    for ti, t in enumerate(toks): n += len(t); ends.add(n - 1); pos2tok += [ti] * len(t)
    o = ''; sp_after = set()
    for ch in unicodedata.normalize('NFC', PUNCT.sub(' ', out)):
        if ch.isspace():
            if o: sp_after.add(len(o) - 1)
        else: o += ch
    blocks = difflib.SequenceMatcher(None, o, cps, autojunk=False).get_matching_blocks()
    mp = {a + q: b + q for a, b, s in blocks for q in range(s)}
    lab = [0] * len(toks); keep = [False] * len(toks)
    for j, i in mp.items():
        if i in ends: keep[pos2tok[i]] = True
    for j in sp_after:
        if j in mp and mp[j] in ends: lab[pos2tok[mp[j]]] = 1
    lab[-1] = 1; keep[-1] = True
    return lab, keep
def score(P, Y):
    p = np.array(P) > 0; y = np.array(Y) > 0; tp = (p & y).sum(); pr = tp / max(1, p.sum()); rc = tp / max(1, y.sum())
    return {'정밀도': round(float(pr) * 100, 1), '재현율': round(float(rc) * 100, 1), 'F1': round(float(200 * pr * rc / max(1e-9, pr + rc)), 1), '띄움자리': int(y.sum())}

# ---- 보낸 면 모으기 ----
files = glob.glob(ROOT + '/7_보내준_면/**/*.json', recursive=True)
pages = {}; why = collections.Counter()
for f in files:
    try: d = json.load(open(f, encoding='utf-8'))
    except Exception: why['읽기 실패'] += 1; continue
    if not d.get('spChecked') or not str(d.get('spaced', '')).strip(): why['띄어쓰기 확인 안 함'] += 1; continue
    w = why_excluded(d)
    if w: why[w] += 1; continue
    key = (str(d.get('src', '')), d.get('page'), d.get('side', ''))
    if key in pages and str(pages[key].get('at', '')) > str(d.get('at', '')): why['같은 면 예전 것'] += 1; continue
    if key in pages: why['같은 면 예전 것'] += 1
    pages[key] = d
book = lambda d: re.sub(r'\s+', ' ', str(d.get('src', ''))).strip() or '이름 없음'
books = sorted({book(d) for d in pages.values()})
is_test = lambda b: (zlib.crc32(b.encode('utf-8')) % 100) < TEST_SHARE * 100
tr = [d for d in pages.values() if not is_test(book(d))]; te = [d for d in pages.values() if is_test(book(d))]
print(f'보낸 면 json {len(files)}개 → 띄어쓰기 확인한 면 {len(pages)}면, 책 {len(books)}종 (학습 {len(tr)}면 / 시험 {len(te)}면)')
print('뺀 까닭:', dict(why))
print('판본:', dict(collections.Counter(d.get('kind', '?') for d in pages.values())), ' 보낸 사람:', dict(collections.Counter(d.get('by', '?') for d in pages.values())))
os.makedirs(SPD, exist_ok=True)
for name, L in (('sp_inbox_train', tr), ('sp_inbox_test', te)):
    with gzip.open(SPD + name + '.txt.gz', 'wt', encoding='utf-8') as g:
        for d in L: g.write(re.sub(r'\s+', ' ', d['spaced']).strip() + '\n')
nch = lambda L: sum(len(prep(d['spaced'])[0]) for d in L)
print(f'학습 {nch(tr):,}자, 시험 {nch(te):,}자 저장: {SPD}')

# ---- 지금 띄어쓰기를 실제 판독문으로 재기 ----
import onnxruntime as ort
sess = ort.InferenceSession(requests.get(RAWG + 'web/spacer.wasm', timeout=120).content)
SV = requests.get(RAWG + 'web/spacer_vocab.json', timeout=60).json(); SI = {g: i for i, g in enumerate(SV)}
def site_space(toks):
    p = sess.run(None, {'x': np.array([[SI.get(g, 1) for g in toks]], np.int64)})[0][0]
    return ''.join(g + (' ' if z > 0 else '') for g, z in zip(toks, p))
R = {}
KN = {'bang': '경판본', 'kyung': '경판본', 'wan': '완판본', 'pilsa': '필사본'}
parts = [('시험용 면', te), ('모든 면', list(pages.values()))]
for kd in sorted({d.get('kind', '?') for d in pages.values()}):   # 판본별(2026-12-15)
    parts.append((KN.get(kd, kd) + ' 모든 면', [d for d in pages.values() if d.get('kind', '?') == kd]))
for part, L in parts:
    acc = {k: ([], []) for k in 'ABC'}
    for d in L:
        toks, Y = prep(d['spaced'])
        if not toks: continue
        orig = ''.join(ln.get('orig', ln.get('text', '')) for ln in d.get('lines', []))
        outs = {'A': d.get('spacedAuto', ''), 'B': site_space(CL.findall(unicodedata.normalize('NFC', re.sub(r'\s+', '', orig)))), 'C': site_space(toks)}
        for k, out in outs.items():
            if not out: continue
            P, keep = labels_from(toks, out)
            acc[k][0].extend(p for p, kk in zip(P, keep) if kk); acc[k][1].extend(y for y, kk in zip(Y, keep) if kk)
    R[part] = {'A 판독기가 낸 띄어쓰기(앞 면 맞추기 포함)': score(*acc['A']), 'B 사이트 모델, 판독문 그대로': score(*acc['B']), 'C 사이트 모델, 고친 글자': score(*acc['C'])}
    for k, v in R[part].items(): print(f'{part:10s} {k:28s} {v}')
stamp = time.strftime('%Y-%m-%d_%H%M')
json.dump({'날짜': stamp, '면': len(pages), '책': len(books), '학습면': len(tr), '시험면': len(te), '시험책': [b for b in books if is_test(b)], '판본별면': {KN.get(k, k): v for k, v in collections.Counter(d.get('kind', '?') for d in pages.values()).items()}, '뺀까닭': dict(why), '결과': R},
          open(ROOT + f'/기록/보낸면_띄어쓰기_{stamp}.json', 'w'), ensure_ascii=False, indent=1)
print('저장', ROOT + f'/기록/보낸면_띄어쓰기_{stamp}.json')
