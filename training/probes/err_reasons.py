# 오류율 높은 작품에서 오류가 어디서 나오는지 작품마다 나눠 본다(Colab, 학습 없음).
# page_probe.py가 남긴 '기록/판독_면진단_<모델>_<시각>.json'(행마다 판독·정답 짝)을 읽는다.
# 쓰는 법(셀): ER_FILE='.../기록/판독_면진단_p7_2026-12-15_2214.json'; exec(requests.get(RAW + 'training/probes/err_reasons.py').text)
#   ER_FILE을 안 주면 가장 최근 파일을 쓴다.
# 작품마다
#   1) 오류 종류: 바꿔 읽음 / 빠뜨림 / 더 읽음
#   2) 무너진 행(한 행 오류 5개 이상)에 몰린 오류 몫, 정답과 판독 길이가 크게 다른 행(행이 빠지거나 겹침) 수
#   3) 바꿔 읽은 음절 가운데 '표기 차이'(ᆞ/ㅏ, 디/지, 샹/상 같은 옛 표기·새 표기)와 첫·가운데·끝소리 하나만 다른 것
#   4) 특수 기호(〃 반복 부호, □, 〔 〕 협주) 맞춤
#   5) 자주 틀리는 짝 12개
# 정답 문장은 찍지 않고 글자 짝과 개수만 찍는다.
import os, re, glob, json, collections, unicodedata
from rapidfuzz.distance import Levenshtein as Lv
ROOT = globals().get('ROOT', '/content/drive/MyDrive/고소설_판독기')
_rec = [d for d in os.listdir(ROOT) if unicodedata.normalize('NFC', d) == '기록'][0]   # 드라이브 이름이 NFD일 수 있어 NFC로 맞춰 찾는다
_fs = sorted(f for f in os.listdir(ROOT + '/' + _rec) if re.match(r'판독_면진단_.*\.json$', unicodedata.normalize('NFC', f)))
fn = globals().get('ER_FILE') or (ROOT + '/' + _rec + '/' + _fs[-1] if _fs else None)
assert fn, '기록 폴더에 판독_면진단_*.json이 없습니다. page_probe.py를 먼저 돌리세요'
D = json.load(open(fn, encoding='utf-8')); print('읽은 파일', fn)
CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
nfc = lambda s: unicodedata.normalize('NFC', s)
toks = lambda s: CL.findall(nfc(s))

def parts(sy):
    d = unicodedata.normalize('NFD', sy); L = re.match('[ᄀ-ᅟꥠ-ꥼ]+', d); r = d[L.end():] if L else d
    V = re.match('[ᅠ-ᆧힰ-ퟆ]+', r); T = r[V.end():] if V else r
    return (L.group() if L else '', V.group() if V else '', T)
OLD = str.maketrans({'ᆞ': 'ᅡ', 'ᆢ': 'ᅳ'})
def modern(sy):
    l, v, t = parts(sy)
    v = v.translate(OLD)
    if l in ('ᄃ', 'ᄐ') and v in ('ᅵ', 'ᅣ', 'ᅧ', 'ᅭ', 'ᅲ'): l = {'ᄃ': 'ᄌ', 'ᄐ': 'ᄎ'}[l]   # 디/지 구개음화
    v = {'ᅣ': 'ᅡ', 'ᅧ': 'ᅥ', 'ᅭ': 'ᅩ', 'ᅲ': 'ᅮ'}.get(v, v) if l in ('ᄉ', 'ᄌ', 'ᄎ', 'ᄊ', 'ᄍ') else v   # 샹/상, 쟝/장
    if l == 'ᄆ' and v == 'ᅳ': v = 'ᅮ'   # 믈/물
    return l + v + t

for work, faces in D.items():
    ok = [f for f in faces if not f.get('정답에 없음')]
    if not ok: continue
    C = collections.Counter(); pairs = collections.Counter(); NE = 0; NG = 0; collapsed = 0; badlen = 0; nl = 0
    sym = collections.Counter()
    for f in ok:
        for L in f['행별']:
            a, g = toks(L.get('판독', '')), toks(L.get('정답', ''))
            if not g and not a: continue
            nl += 1; NG += len(g); e = L.get('오류', 0); NE += e
            if e >= 5: collapsed += e
            if g and abs(len(a) - len(g)) > max(3, 0.25 * len(g)): badlen += 1
            for ch in '〃□〔〕':
                sym[ch + ' 정답'] += g.count(ch); sym[ch + ' 판독'] += a.count(ch)
            for o in Lv.opcodes(a, g):
                op, i1, i2, j1, j2 = o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end
                if op == 'replace':
                    for x, y in zip(a[i1:i2], g[j1:j2]):
                        C['바꿔 읽음'] += 1; pairs[(y, x)] += 1
                        if modern(x) == modern(y): C['  그중 표기 차이'] += 1
                        else:
                            px, py = parts(x), parts(y)
                            if sum(p != q for p, q in zip(px, py)) == 1: C['  그중 소리 하나만 다름'] += 1
                    d = (i2 - i1) - (j2 - j1)
                    if d > 0: C['더 읽음'] += d
                    elif d < 0: C['빠뜨림'] += -d
                elif op == 'delete': C['더 읽음'] += i2 - i1
                elif op == 'insert': C['빠뜨림'] += j2 - j1
    tot = sum(v for k, v in C.items() if not k.startswith(' ')) or 1
    print(f'\n## {work}: 면 {len(ok)}, 행 {nl}, 정답 {NG}자, 행 오류 합 {NE} ({100 * NE / max(1, NG):.1f}%)')
    for k in ('바꿔 읽음', '  그중 표기 차이', '  그중 소리 하나만 다름', '빠뜨림', '더 읽음'):
        print(f'   {k}: {C[k]} ({100 * C[k] / tot:.0f}%)')
    print(f'   무너진 행(오류 5개 이상)에 몰린 오류: {100 * collapsed / max(1, NE):.0f}%, 길이가 크게 어긋난 행 {badlen}/{nl}')
    print('   특수 기호(정답/판독):', ', '.join(f"{ch} {sym[ch + ' 정답']}/{sym[ch + ' 판독']}" for ch in '〃□〔〕' if sym[ch + ' 정답'] or sym[ch + ' 판독']) or '없음')
    print('   자주 틀리는 짝(정답→판독):', ', '.join(f'{y}→{x} {n}' for (y, x), n in pairs.most_common(12)))
