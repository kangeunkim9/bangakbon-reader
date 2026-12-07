# 필사본 표기 점검(Colab, GPU 필요 없음). 언어 모델과 학습 정답이 검증 필사본과 다른 표기 쪽으로 기울어 있는지 본다.
# 쓰는 법(셀): exec(requests.get(RAW + 'training/probes/orth_check_pilsa.py').text)
# 왜: 필사본 오류 분석에서 디→지·듕→즁·내→ᄂᆡ는 보정을 켤 때만 생겼다(언어 모델 탓). 믈→물·블→불 등은 판독 모델 탓.
#   언어 모델·학습 정답에서 '디'가 '지'보다 훨씬 드물면, 검증 작품이 '디'로 적어도 보정이 '지'로 끌어당긴다.
# 하는 일: 헷갈리는 짝(디/지 등)마다 '앞 글자'의 몫(예: 디/(디+지))을
#   1) 필사본 언어 모델 재료(AI허브 필사본 정답, 원문+정답 작품 행. build_lm_pilsa.py와 같은 거름) 전체와 책별
#   2) 검증 필사본 6종의 정답
#   으로 나란히 센다. 책별 몫의 퍼짐(사분위)도 찍어, 책마다 표기가 갈리는지(필사자 차이) 본다.
#   + 같은 낱말 꼴 짝(하디/하지, 아니디/아니지 등)도 따로 센다.
# 결과: '기록/필사본_표기점검_<시각>.json'. 정답 문장은 남기지 않고 개수만 남긴다.
import os, re, json, zipfile, collections, unicodedata, datetime, glob, sys, requests
import numpy as np
ROOT = '/content/drive/MyDrive/방각본_판독기'
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
nfc = lambda s: unicodedata.normalize('NFC', s); nfd = lambda s: unicodedata.normalize('NFD', s)
fixt = lambda s: nfc(nfd(s).replace('ᅌ', 'ᄋ'))
PAIRS = [('디', '지'), ('듕', '즁'), ('뎌', '져'), ('됴', '죠'), ('텬', '쳔'), ('내', 'ᄂᆡ'), ('대', 'ᄃᆡ'), ('하', 'ᄒᆞ'),
         ('믈', '물'), ('블', '불'), ('플', '풀'), ('븡', '붕'), ('ᄉᆞ', '사'), ('ᄌᆞ', '자')]
WORDS = [('하디', '하지'), ('아니디', '아니지'), ('엇디', '엇지'), ('뎌', '저'), ('텬하', '천하'), ('됴흔', '죠흔')]
HG = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|[가-힣]')
syl = lambda s: HG.findall(nfc(s))

# ---- 1) 언어 모델 재료: build_lm_pilsa.py의 거름 부분을 그대로 가져와 돌린다(그림은 풀지 않음) ----
_s = requests.get(RAWG + 'training/build_lm_pilsa.py', timeout=60).text
_s = _s[:_s.index("print('책', len(books)")]
_s = re.sub(r'\nsite = json\.loads[^\n]*\nV0 = [^\n]*', '\n', _s)
exec(_s, globals())
print('언어 모델 재료: 책', len(books), '행', sum(len(v) for v in books.values()), flush=True)

def count(texts):
    c = collections.Counter(); w = collections.Counter()
    for t in texts:
        s = syl(t); c.update(s); j = ''.join(s)
        for a, b in WORDS: w[a] += j.count(a); w[b] += j.count(b)
    return c, w
share = lambda c, a, b: (c[a] / (c[a] + c[b]) if c[a] + c[b] else None, c[a] + c[b])

SRC = {}
SRC['AI허브 필사본'] = count(t for b, v in books.items() if not b.startswith('book_lines:') for t in v)
SRC['원문+정답 작품'] = count(t for b, v in books.items() if b.startswith('book_lines:') for t in v)
BOOK = {b: count(v)[0] for b, v in books.items() if len(v) >= 200}

# ---- 2) 검증 필사본 정답 ----
_e = requests.get(RAWG + 'training/eval_book.py', timeout=60).text
_e = _e[_e.index('HG = re.compile'):_e.index('read_gt.__wrapped_raw__')]
exec(_e, globals())
natkey = lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', nfc(s))]
V8 = glob.glob(ROOT + '/8_*')[0]
VAL = {}
for n in [110, 117, 149, 150, 96, 23]:
    c = [d for d in glob.glob(V8 + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    if not c: print('못 찾음', n); continue
    fs = sorted([os.path.join(c[0], f) for f in os.listdir(c[0]) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))], key=natkey)
    VAL[nfc(os.path.basename(c[0]))[:20]] = count([read_gt(fs)])
SRC['검증 필사본(합)'] = (sum((v[0] for v in VAL.values()), collections.Counter()), sum((v[1] for v in VAL.values()), collections.Counter()))

# ---- 찍기 ----
def fmt(x):
    s, n = x
    return f'{"  -  " if s is None else f"{100 * s:5.1f}"}%({n})'
print('\n[짝마다 앞 글자의 몫]  예: 디/지 → 디/(디+지).  (괄호: 둘을 합한 개수)')
print(f'{"짝":8s}' + ''.join(f'{k:>18s}' for k in SRC) + '   책별 몫 25%·50%·75%(200행 넘는 책)')
OUT = {'짝': {}, '낱말': {}, '검증 작품별': {}}
for a, b in PAIRS:
    row = [share(SRC[k][0], a, b) for k in SRC]
    bs = [share(c, a, b)[0] for c in BOOK.values() if share(c, a, b)[1] >= 20]
    q = np.percentile(bs, [25, 50, 75]) if bs else [np.nan] * 3
    print(f'{a + "/" + b:8s}' + ''.join(f'{fmt(x):>18s}' for x in row) + f'   {100*q[0]:5.1f} {100*q[1]:5.1f} {100*q[2]:5.1f}  ({len(bs)}책)')
    OUT['짝'][a + '/' + b] = {**{k: list(x) for k, x in zip(SRC, row)}, '책별 사분위': [float(x) for x in q], '책 수': len(bs)}
    OUT['검증 작품별'][a + '/' + b] = {k: list(share(v[0], a, b)) for k, v in VAL.items()}
print('\n[검증 작품별 앞 글자의 몫]')
for a, b in PAIRS[:8]:
    print(f'{a + "/" + b:8s}' + '  '.join(f'{k[:8]} {fmt(share(v[0], a, b))}' for k, v in VAL.items()))
print('\n[같은 낱말 꼴의 몫]')
for a, b in WORDS:
    row = [share(SRC[k][1], a, b) for k in SRC]
    print(f'{a + "/" + b:10s}' + ''.join(f'{fmt(x):>18s}' for x in row)); OUT['낱말'][a + '/' + b] = {k: list(x) for k, x in zip(SRC, row)}
# 디를 거의 안 쓰는 책과 많이 쓰는 책이 얼마나 되나(필사자·시기 차이)
bs = sorted(((share(c, '디', '지')[0], share(c, '디', '지')[1], b) for b, c in BOOK.items() if share(c, '디', '지')[1] >= 50))
print('\n디/(디+지)가 낮은 책 5:', [(round(100 * s, 1), n, b[-30:]) for s, n, b in bs[:5]])
print('디/(디+지)가 높은 책 5:', [(round(100 * s, 1), n, b[-30:]) for s, n, b in bs[-5:]])
OUT['디 몫 분포'] = [round(s, 3) for s, n, b in bs]
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/필사본_표기점검_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump(OUT, open(fn, 'w'), ensure_ascii=False, indent=1); print('저장', fn)
