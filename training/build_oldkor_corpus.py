# 옛한글 사전학습(ByT5)용 말뭉치를 만든다(Colab). 결과는 드라이브에만 둔다(저장소에 올리지 않음).
#
# 쓰는 글
#   1) 국어 역사 자료 말뭉치(KOHICO) 2023·2024·2025 원자료(4_말뭉치_비공개/kohico_raw, XML의 <sent> 본문)
#   2) AI허브 필사본 정답 행(3_AI허브_원본/aihub_pilsa/aihub_pilsa_lines_all.zip)
#   3) 판독기 학습용 행 정답(2_학습용_행자료/book_lines.zip)
#   4) 장서각·세종 전사(4_말뭉치_비공개/byt5_hanja/hanja_train.jsonl.gz의 본문)
# 빼는 글
#   - 검증 작품 전부(8_검증용_작품 폴더의 작품 이름, 판종 가리지 않음). 같은 작품의 다른 판도 뺀다(조심하는 쪽)
#   - 시험용: 유이양문록(한자 병기 시험 면 포함)·명행정의록8·경주최씨댁한글편지(build_lm_pilsa.py와 같음)
#
# 쓰는 법
#   OK_DRY = True;  exec(requests.get(RAW + 'training/build_oldkor_corpus.py').text)   # 무엇을 넣고 빼는지만 찍어 봄
#   OK_DRY = False; exec(...)                                                            # 4_말뭉치_비공개/byt5_oldkor/corpus.jsonl.gz 저장
import os, re, io, json, gzip, glob, zipfile, html, random, collections, unicodedata, time
ROOT = '/content/drive/MyDrive/방각본_판독기'
OUTD = ROOT + '/4_말뭉치_비공개/byt5_oldkor'
DRY = globals().get('OK_DRY', True)
nfc = lambda s: unicodedata.normalize('NFC', s)
t0 = time.time()
try:
    import hypua2jamo
except ImportError:
    os.system('pip -q install hypua2jamo'); import hypua2jamo
PUA = re.compile('[-]')
def norm(s):
    if PUA.search(s): s = hypua2jamo.translate(s, composed=True)
    return nfc(s)

# ---- 검증 작품 이름 ----
def val_works():
    vd = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('8_')]
    w = set()
    for dp, dn, fn in (os.walk(vd[0]) if vd else []):
        if nfc(os.path.basename(dp)) == '원문': continue
        if '_제외_' in nfc(dp): continue
        for d in dn:
            if '_' not in d or nfc(d).startswith('_'): continue
            name = re.sub(r'\(.*?\)', '', re.sub(r'^\d+\.\s*', '', nfc(d)).split('_')[0]).strip()
            if name: w.add(name)
    return w
VW = val_works(); VW.discard('완월회맹연')
# 한자로 된 작품 이름(趙雄傳 등)은 한글 독음도 함께 넣는다(조웅전)
try:
    import hanja
except ImportError:
    os.system('pip -q install hanja'); import hanja
def dueum(w):   # 량→양처럼 ㄹ+ㅑㅕㅛㅠㅣㅖ를 ㅇ으로(두음 법칙을 낱말 안에도 적용한 느슨한 꼴)
    o = []
    for c in w:
        x = ord(c) - 0xAC00
        if 0 <= x < 11172 and x // 588 == 5 and (x % 588) // 28 in (2, 6, 7, 12, 17, 20):
            c = chr(0xAC00 + 11 * 588 + x % 588)
        o.append(c)
    return ''.join(o)
HV = {hanja.translate(w, 'substitution') for w in VW if re.search('[\u4e00-\u9fff]', w)}
VW |= HV | {dueum(w) for w in HV}   # 학습 코드와 같이 전부 학습에 씀(2026-11-29)
HOLD = re.compile(r'유이양문록|뉴니냥문녹|유니양문록|명행정의록8|경주최씨댁한글편지')

# 옛 표기와 현대 이름을 느슨하게 맞추기: 받침·아래아·구개음화 차이를 줄여 비교
def loose(s):
    s = re.sub(r'[\s\(\)\[\]·,.]', '', nfc(s))
    s = unicodedata.normalize('NFD', s)
    s = re.sub('[ᄂᄅᄋ](?=[ᅣᅤᅧᅨᅭᅲᅵ])', 'ᄋ', s)   # 량·냥·양, 린·닌·인을 같게
    s = s.replace('ᆞ', 'ᅡ').replace('ᆢ', 'ᅡ')          # 아래아 → ㅏ
    rep = {'ᄐ': 'ᄃ', 'ᄎ': 'ᄌ', 'ᄅ': 'ᄂ'}      # ㅌ→ㄷ, ㅊ→ㅈ, ㄹ→ㄴ(두음)
    s = ''.join(rep.get(c, c) for c in s)
    s = s.replace('ᅧ', 'ᅥ').replace('ᅭ', 'ᅩ').replace('ᅲ', 'ᅮ').replace('ᅣ', 'ᅡ').replace('ᅴ', 'ᅵ').replace('ᅨ', 'ᅦ').replace('ᅤ', 'ᅢ')  # 이중모음 단순화(ㅢ→ㅣ 등)
    return nfc(s)
VWL = {loose(w): w for w in VW}
def val_hit(*names):
    """제목들 가운데 검증 작품 이름을 품은 것이 있으면 그 작품 이름"""
    for n in names:
        if not n: continue
        ln = loose(n)
        for k, w in VWL.items():
            kk = re.sub('전$', '', k)
            if len(kk) >= 2 and kk in ln: return w
    return None

docs = []   # (출처, 작품, 본문)
drop = collections.Counter(); dropped = collections.defaultdict(set)

# ---- 1) KOHICO ----
SENT = re.compile(r'<sent\b[^>]*>(.*?)</sent>', re.S)
def field(t, tag):
    return [html.unescape(re.sub(r'<[^>]+>', '', m)).strip() for m in re.findall(rf'<{tag}\b[^>]*>(.*?)</{tag}>', t, re.S)]
for z in sorted(glob.glob(ROOT + '/4_말뭉치_비공개/kohico_raw/*/*.zip')):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if not n.lower().endswith('.xml'): continue
            t = zf.read(n).decode('utf-8-sig', 'replace')
            head = t[:t.find('</teiHeader>')] if '</teiHeader>' in t else t[:8000]
            titles = field(head, 'title') + field(head, 'full_name') + field(head, 'nikl_name') + field(head, 'general_name') + field(head, 'another_name')
            name = (field(head, 'general_name') or field(head, 'title') or [n])[0]
            if HOLD.search(' '.join(titles)): drop['KOHICO 시험용'] += 1; dropped['시험용'].add(name); continue
            hit = val_hit(*titles)
            if hit: drop['KOHICO 검증'] += 1; dropped[hit].add(name); continue
            body = '\n'.join(html.unescape(re.sub(r'<[^>]+>', '', s)).strip() for s in SENT.findall(t))
            body = norm(body)
            if len(body) >= 20: docs.append(('kohico', name, body))
print('KOHICO 문서', sum(1 for d in docs if d[0] == 'kohico'), int(time.time() - t0), '초', flush=True)

# ---- 2) AI허브 필사본 ----
def book_work(b):
    m = re.match(r'(필사본|목판본)_\d+_[^_]+_(.+?)(?:_\d+)?$', nfc(b))
    return (re.sub(r'\d+$', '', m.group(2)), m.group(1)) if m else (nfc(b), '필사본')
books = collections.OrderedDict()
AZ = ROOT + '/3_AI허브_원본/aihub_pilsa/aihub_pilsa_lines_all.zip'
if os.path.exists(AZ):
    with zipfile.ZipFile(AZ) as z:
        name = [n for n in z.namelist() if n.endswith('lines.jsonl')][0]
        for l in z.open(name):
            r = json.loads(l); b = r['book']; w, kind = book_work(b)
            if HOLD.search(nfc(b)): drop['AI허브 시험용'] += 1; continue
            hit = val_hit(w)
            if hit: drop['AI허브 검증'] += 1; dropped[hit].add(w); continue
            books.setdefault(('aihub', w, b), []).append(norm(r['text']))
# ---- 3) 판독기 학습용 행 ----
BL = ROOT + '/2_학습용_행자료/book_lines.zip'
if os.path.exists(BL):
    with zipfile.ZipFile(BL) as z:
        name = [n for n in z.namelist() if n.endswith('lines.jsonl')][0]
        for l in z.open(name):
            r = json.loads(l); b = r.get('book', r['img'].split('/')[0])
            w = re.sub(r'\(.*?\)', '', re.sub(r'^\d+\.\s*', '', nfc(b)).split('_')[0]).strip()
            if HOLD.search(nfc(b)): drop['행자료 시험용'] += 1; continue
            hit = val_hit(w)
            if hit: drop['행자료 검증'] += 1; dropped[hit].add(w); continue
            books.setdefault(('lines', w, b), []).append(norm(r['text']))
for (src, w, b), ls in books.items(): docs.append((src, w, '\n'.join(ls)))
# ---- 4) 장서각·세종 전사 ----
HJ = ROOT + '/4_말뭉치_비공개/byt5_hanja/hanja_train.jsonl.gz'
if os.path.exists(HJ):
    byw = collections.defaultdict(list)
    for l in gzip.open(HJ, 'rt', encoding='utf-8'):
        r = json.loads(l)
        if HOLD.search(r['w']) or val_hit(r['w']): drop['장서각 제외'] += 1; continue
        byw[r['w']].append(norm(r['t']))
    for w, ls in byw.items(): docs.append(('jsg', w, '\n'.join(ls)))

# ---- 보고 ----
by = collections.Counter(); byb = collections.Counter()
for s, w, t in docs: by[s] += 1; byb[s] += len(t.encode('utf-8'))
print('\n출처별 문서 수·크기')
for s in by: print(f'  {s:8} {by[s]:>6}개  {byb[s]/1e6:8.1f}MB')
print(f'  합계 {sum(byb.values())/1e6:.1f}MB')
print('\n뺀 수:', dict(drop))
print('\n검증 작품 이름', len(VW), '개:', ', '.join(sorted(VW)))
print('\n검증 작품 때문에 뺀 문서(작품 ← 뺀 제목):')
for k in sorted(dropped): print(f'  {k} ← ' + ', '.join(sorted(dropped[k]))[:300])
pua = sum(len(PUA.findall(t)) for _, _, t in docs); print('\n남은 PUA 글자', pua)
random.seed(0)
for s, w, t in random.sample(docs, min(6, len(docs))): print(f'\n[{s}] {w}: {t[:120]!r}')

if not DRY:
    os.makedirs(OUTD, exist_ok=True)
    random.shuffle(docs)
    with gzip.open(OUTD + '/corpus.jsonl.gz', 'wt', encoding='utf-8') as f:
        for s, w, t in docs: f.write(json.dumps({'src': s, 'w': w, 't': t}, ensure_ascii=False) + '\n')
    json.dump({'docs': len(docs), 'bytes': dict(byb), 'drop': dict(drop), 'val_works': sorted(VW),
               'dropped': {k: sorted(v) for k, v in dropped.items()}},
              open(OUTD + '/corpus_info.json', 'w'), ensure_ascii=False, indent=1)
    print('\n저장:', OUTD + '/corpus.jsonl.gz', f'{os.path.getsize(OUTD + "/corpus.jsonl.gz")/1e6:.1f}MB', int(time.time() - t0), '초')
