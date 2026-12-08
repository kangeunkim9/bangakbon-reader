# 필사본용 언어 모델(자모 7-gram)을 만든다(Colab). 사이트 언어 모델(lm7.gz.wasm)과 같은 방식이고, 글만 필사본 정답으로 바꾼다.
# 쓰는 글: AI허브 필사본 정답(aihub_pilsa_lines_all.zip의 lines.jsonl, 그림은 풀지 않음) + 원문+정답 작품 행(book_lines.zip)
# 빼는 글: 학습 시험용(유이양문록·명행정의록8·경주최씨댁한글편지), 언간, 그리고 8_검증용_작품 폴더에 있는 작품 전부(필사본 갈래)
#   → 검증 작품이 빠져 있으므로 이 파일로 잰 점수는 부풀지 않는다.
# 결과: 4_말뭉치_비공개/lm7_pilsa.gz (저장소·사이트에는 올리지 않는다. 공개하려면 자료 이용 조건 확인이 먼저)
# 쓰는 법: LMP_MINC=2; LMP_UNIT='line'; exec(requests.get(RAW + 'training/build_lm_pilsa.py').text)
#   LMP_UNIT='line'이면 한 행을 한 덩어리로 센다(사이트가 행마다 따로 읽기 때문). 'book'이면 책 하나를 이어 붙여 센다.
import os, re, json, gzip, zipfile, collections, unicodedata, time, requests
ROOT = '/content/drive/MyDrive/방각본_판독기'
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
nfc = lambda s: unicodedata.normalize('NFC', s); nfd = lambda s: unicodedata.normalize('NFD', s)
MINC = globals().get('LMP_MINC', 2); UNIT = globals().get('LMP_UNIT', 'line')
OUT = globals().get('LMP_OUT', ROOT + '/4_말뭉치_비공개/lm7_pilsa.gz')
t0 = time.time()

site = json.loads(gzip.decompress(requests.get(RAWG + 'web/lm7.gz.wasm', timeout=120).content))
V0 = set(site['ctx'][''][2].keys())          # 사이트 언어 모델과 같은 자모 목록
fixt = lambda s: nfc(nfd(s).replace('ᅌ', 'ᄋ')).replace('격자', '')   # '격자': 장서각 전사문의 빈칸 표시(필사자가 문장 사이를 띄워 쓴 자리)가 글자로 남은 것(원문+정답 작품 행)

# 검증 작품 이름(학습 코드 train_svtrv2_pilsa.py와 같은 규칙)
def val_works():
    vd = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('8_')]
    w = set()
    for dp, dn, fn in (os.walk(vd[0]) if vd else []):
        if nfc(os.path.basename(dp)) == '원문': continue
        for d in dn:
            if '_' not in d: continue
            parts = re.sub(r'^\d+\.\s*', '', nfc(d)).split('_')
            name = re.sub(r'\(.*?\)', '', parts[0]).strip(); kind = parts[1] if len(parts) > 1 else ''
            if '필사본' in kind or '미상' in kind or not kind: w.add(name)
    return w
VW = val_works()
VW.discard('완월회맹연')   # 학습 코드와 같이: 검증 목록에는 있지만 전부 학습에 쓰기로 함(2026-11-29), 검증 세트에도 없음
def book_work(b):
    m = re.match(r'(필사본|목판본)_\d+_[^_]+_(.+?)(?:_\d+)?$', nfc(b))
    return (re.sub(r'\d+$', '', m.group(2)), m.group(1)) if m else (nfc(b), '필사본')
HOLD = re.compile(r'유이양문록|명행정의록8_|경주최씨댁한글편지')
EONGAN = re.compile(r'편지|언간|간찰|서간|서찰|간독')

books = collections.OrderedDict(); drop = collections.Counter()
with zipfile.ZipFile(ROOT + '/3_AI허브_원본/aihub_pilsa/aihub_pilsa_lines_all.zip') as z:
    name = [n for n in z.namelist() if n.endswith('lines.jsonl')][0]
    for l in z.open(name):
        r = json.loads(l); b = r['book']; w, kind = book_work(b)
        if kind != '필사본': drop['목판본'] += 1; continue
        if HOLD.search(b): drop['시험용'] += 1; continue
        if EONGAN.search(nfc(b)): drop['언간'] += 1; continue
        if w in VW: drop['검증 작품:' + w] += 1; continue
        books.setdefault(b, []).append(fixt(r['text']))
BL = ROOT + '/2_학습용_행자료/book_lines.zip'
if os.path.exists(BL):
    with zipfile.ZipFile(BL) as z:
        name = [n for n in z.namelist() if n.endswith('lines.jsonl')][0]
        for l in z.open(name):
            r = json.loads(l); b = 'book_lines:' + r.get('book', r['img'].split('/')[0])
            w = re.sub(r'^\d+\.\s*', '', nfc(b.split(':', 1)[1])).split('_')[0]
            if re.sub(r'\(.*?\)', '', w).strip() in VW: drop['검증 작품:' + w] += 1; continue
            books.setdefault(b, []).append(fixt(r['text']))
print('책', len(books), '행', sum(len(v) for v in books.values()), '/ 뺀 행', dict(drop.most_common(12)), flush=True)

def seqs():
    for b, lines in books.items():
        if UNIT == 'book': yield [c for c in nfd(''.join(lines)) if c in V0]
        else:
            for t in lines:
                u = [c for c in nfd(t) if c in V0]
                if len(u) >= 2: yield u
N = 7; LC = collections.Counter()
for u in seqs():
    u = ['^'] * (N - 1) + u
    for i in range(N - 1, len(u)):
        for n in range(N): LC[(''.join(u[i - n:i]), u[i])] += 1
LH = collections.Counter(); LTY = collections.Counter()
for (h, c), n in LC.items(): LH[h] += n; LTY[h] += 1
# LMP_MINCS=[3, 5, 8]처럼 주면 한 번 센 것으로 여러 크기를 만든다(드물게 나온 3글자 이상 문맥을 버리는 기준)
for mc in globals().get('LMP_MINCS', [MINC]):
    ctx = {}
    for (h, c), n in LC.items():
        if len(h) >= 3 and n < mc: continue
        e = ctx.setdefault(h, [LH[h], LTY[h], {}]); e[2][c] = n
    js = {'N': 7, 'V': len(V0), 'ctx': ctx}
    b = gzip.compress(json.dumps(js, ensure_ascii=False, separators=(',', ':')).encode(), 9)
    out = OUT if mc == MINC and 'LMP_MINCS' not in globals() else OUT.replace('.gz', f'_m{mc}.gz')
    open(out, 'wb').write(b)
    print('저장', out, '문맥', len(ctx), f'{len(b) / 1e6:.1f}MB', int(time.time() - t0), '초', flush=True)
