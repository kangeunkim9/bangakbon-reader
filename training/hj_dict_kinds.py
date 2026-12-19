# 한자 병기 사전(web/hj_dict.json)에 '미리 달 표기'(p)와 '띄우지 않을 표기'(x) 목록을 더한다.
# 병기 기준(2026-12-18 저장소 주인이 새로 정함, AGENTS.md): 지명·국가명, 역사적·제도적 뜻이 있는 관직명, 성어·고사, 연호·왕조명,
# 문헌명, 제도·의례의 어려운 말은 달고, 인명·흔한 호칭·익숙한 관직명·쉬운 한자어·성씨는 달지 않는다.
# 쓰는 법: python3 training/hj_dict_kinds.py <말뭉치 폴더> [<말뭉치 폴더> ...]
#   말뭉치 폴더: '표기(漢字)' 꼴로 병기한 전사문(.txt, 장서각 원문 텍스트·세종 역사 말뭉치 등). 검증 작품은 이름으로 뺀다.
#   이 자료는 저장소에 올리지 않는다(드라이브 4_말뭉치_비공개 등에만 둔다). 결과 사전에는 표기 목록만 들어간다.
# 하는 일
#   1) 말뭉치에서 사전 표기마다 '한자를 단 횟수'와 '한자 없이 쓴 횟수'를 센다(어절 맨 앞에서, 뒤가 조사·어미이거나 없을 때).
#   2) x(띄우지 않음): 한 글자 표기, 그리고 50번 넘게 나오는데 한자를 단 비율이 2% 안 되는 표기
#      (하여·ᄒᆞᆫ·집의·나의처럼 거의 늘 우리말이나 '말+조사'로 쓰이는 표기).
#   3) p(미리 달기): 우리말샘 뜻풀이(web/hj_gloss.json)로 보아 관직·지명·성어인 표기. 인명과, 우리말샘에 없는 표기(작품 속
#      인명이 대부분이고 한자를 확정하기 어려움)는 미리 달지 않는다. 나머지 한자어는 병기 창에서 후보(파란 점선)로만 보인다.
#   병기 창은 p·x가 없는 예전 사전 파일을 넣어도 예전처럼(빈도 규칙으로 미리 달기) 돌아간다.
import sys, os, re, json, glob, unicodedata, collections
try:
    import hypua2jamo
except ImportError:
    hypua2jamo = None
N = lambda s: unicodedata.normalize('NFC', s)
HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, '..', 'web')
D = json.load(open(os.path.join(WEB, 'hj_dict.json'), encoding='utf-8'))
GL = json.load(open(os.path.join(WEB, 'hj_gloss.json'), encoding='utf-8'))
A, C = D['a'], D['c']
G0 = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
G = lambda s: G0.findall(N(s))
ONE = {N(x) for x in '이 의 을 를 은 는 과 와 로 도 긔 게 셔 라 니 며 고 여 야 ᄒᆞ 하 오 요 가 ᄂᆞᆫ ᄅᆞᆯ ᄋᆞᆯ ᄋᆡ 에 예 ᄭᅴ 께 ᄭᅦ ᄒᆞᆫ ᄒᆞᆯ ᄒᆞᆷ ᄒᆡ 히 ᄂᆡ ᄉᆡ ᄒᆞ고 ᄋᆞ ㅣ'.split()}
T = {N(t) for t in D['t'] if len(G(t)) > 1 or N(t) in ONE}
# 검증 작품(학습·사전에 넣지 않는 작품)과 학습 중 시험 작품은 세지 않는다
VAL = re.compile(r'구운몽|당태종|백학선|삼설기|숙영낭자|양풍|용문|월왕|적성의|진대방|초한|퇴별가|홍길동|금방울|金鈴|금향|쌍주기연|숙향|임장군|현수문|심청|심쳥|'
                 r'계해반정|산성일기|山城日記|북송연의|빙빙|현씨양웅|玄氏兩雄|옥루몽|한조삼성|유이양문|정수경|졍슈경|졍두경')
HZ = r'[㐀-鿿豈-﫿]'
ANN = re.compile(r'\((' + HZ + r'+)\)')
LEAD = re.compile(r'^[“”"‘’\'(（《「『〔\[]+')
TAILP = re.compile(r'[“”"‘’\'),.!?）》」』〕\]]')


def read(f):
    b = open(f, 'rb').read()
    for enc in ('utf-8', 'utf-16', 'cp949'):
        try:
            t = b.decode(enc); break
        except UnicodeDecodeError:
            t = None
    if t is None: return None
    if hypua2jamo: t = hypua2jamo.translate(t, composed=True)   # 옛 한컴 PUA 옛한글
    return N(re.sub(r'<[^>]*>', ' ', t))


def count(dirs):
    forms = set(A) | set(C)
    ann, plain, used = collections.Counter(), collections.Counter(), 0
    files = [f for d in dirs for f in glob.glob(os.path.join(d, '**', '*.txt'), recursive=True) if not VAL.search(N(f))]
    for f in files:
        t = read(f)
        if not t or len(re.findall(r'[가-힣ᄀ-ᇿ]\(' + HZ, t)) < 50: continue   # 병기한 전사본만
        used += 1
        for tok in t.split():
            tok = LEAD.sub('', tok); m = ANN.search(tok)
            if m:
                pre = G(tok[:m.start()]); n = len(m.group(1))
                if len(pre) >= n: ann[''.join(pre[-n:])] += 1
                continue
            g = G(tok)
            for L in range(min(6, len(g)), 0, -1):
                f_ = ''.join(g[:L])
                if f_ in forms:
                    rest = TAILP.sub('', ''.join(g[L:]))
                    if rest == '' or rest in T: plain[f_] += 1
                    break
    print('센 전사본', used, '/', len(files), '파일', flush=True)
    return ann, plain


# 말뭉치 수가 적어 비율로는 못 거르지만 늘 우리말(용언 활용형)로 읽어야 하는 표기. 판독기에서 보고 더한다
NATIVE = {N(x) for x in '하고 하리 하사 하셔 하시 하여 허다 허시 허여 ᄒᆡ게 ᄒᆡ셔 ᄒᆡ시 ᄃᆡ야 ᄃᆡ오 호ᄆᆡ 호매 호셔 호시 호리 후면 안져'.split()}
PER = re.compile(r'\((?:B\.C\.)?\??\d*~|의 호\.|의 자\.|자는 |이름은 |성은 ')
PLA = re.compile(r'(있는|있던) (산|강|바다|도시|섬|호수|나라|고을|면|군|읍)|행정 구역|도읍|우리 한자음으로 읽|여러 나라|오랑캐|민족|왕조')


def kind(h):
    g = GL.get(h); txt = ' '.join(x[1] for x in g) if g else ''
    if g and re.search(r'벼슬|관직|품계', txt): return '관직'
    if g and PER.search(txt): return '인명'
    if g and PLA.search(txt): return '지명'
    if len(h) >= 4 and (not g or re.search(r'이르는 말|뜻으로|비유적', txt)): return '성어'
    if not g: return '고유'
    return '일반'


# 사람이 고친 사전 오류(판독기·병기 검수에서 찾음). 표기 → 바른 한자, None이면 미리 달지 않음
FIX = {'ᄉᆞ즉동혈': '死則同穴', 'ᄉᆞᄌᆞᆨ동혈': '死則同穴'}
NOPRE = {N(x) for x in '조용'.split()}   # 調用(벼슬아치를 뽑아 씀)보다 '조용히'의 우리말로 읽히는 일이 훨씬 많음


def fix():
    for f, h in FIX.items():
        f = N(f)
        if f in A: A[f] = h
    D['p'] = sorted(set(D.get('p', [])) - NOPRE)


def main(dirs):
    if dirs == ['--fix']:   # 말뭉치 없이 고침표만 적용
        fix(); json.dump(D, open(os.path.join(WEB, 'hj_dict.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':')); print('고침표 적용'); return
    for f, h in FIX.items():
        if N(f) in A: A[N(f)] = h
    ann, plain = count(dirs)
    rate = lambda f: (ann[f], plain[f], ann[f] / (ann[f] + plain[f]) if ann[f] + plain[f] else None)
    X, P, K = set(), set(), collections.Counter()
    for f in set(A) | set(C):
        a, p, r = rate(f)
        if len(G(f)) < 2 or f in NATIVE or (a + p >= 50 and r < 0.02): X.add(f); K['x'] += 1; continue
        if f not in A: continue
        k = kind(A[f]); K[k] += 1
        if f in NOPRE: continue
        if k in ('관직', '지명', '성어') and (r is None or a + p < 20 or r >= 0.05): P.add(f)   # 인명·고유는 2026-12-18 기준으로 미리 달지 않음
    D['p'] = sorted(P); D['x'] = sorted(X)
    json.dump(D, open(os.path.join(WEB, 'hj_dict.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
    print('종류', dict(K), '/ 미리 달기', len(P), '/ 띄우지 않음', len(X), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or ['/content/drive/MyDrive/고소설_판독기/4_말뭉치_비공개'])
