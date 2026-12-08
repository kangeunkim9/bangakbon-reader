# '격자' 점검(Colab, GPU 필요 없음). 필사본 판독기가 빈칸(필사자가 문장 사이를 띄워 쓴 자리)을 '격자'라는 글자로 읽는 까닭을 찾는다.
# 쓰는 법(셀): exec(requests.get(RAW + 'training/probes/gyeokja_check.py').text)
# 하는 일: 필사본 언어 모델 재료(AI허브 필사본 정답, 원문+정답 작품 행. build_lm_pilsa.py와 같은 거름)에서
#   '격자'가 몇 번, 어느 책에, 어떤 모양(홀로 쓴 '격자', 괄호 안, 앞뒤 글자)으로 나오는지 센다. 검증 필사본 정답도 함께 본다.
# 결과는 화면에만 찍는다(정답 문장은 앞뒤 몇 글자만).
import os, re, json, glob, collections, unicodedata, requests
ROOT = '/content/drive/MyDrive/방각본_판독기'
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
nfc = lambda s: unicodedata.normalize('NFC', s)
_s = requests.get(RAWG + 'training/build_lm_pilsa.py', timeout=60).text
_s = _s[:_s.index("print('책', len(books)")]
_s = re.sub(r'\nsite = json\.loads[^\n]*\nV0 = [^\n]*', '\n', _s)
exec(_s, globals())
W = re.compile('격자')
tot = collections.Counter(); per = collections.Counter(); ctx = collections.Counter(); ex = []
nline = 0
for b, v in books.items():
    src = '원문+정답 작품' if b.startswith('book_lines:') else 'AI허브 필사본'
    for t in v:
        t = nfc(t); nline += 1
        for m in W.finditer(t):
            tot[src] += 1; per[b] += 1
            a, z = t[max(0, m.start() - 3):m.start()], t[m.end():m.end() + 3]
            ctx[('앞:' + (a[-1:] or '^')) + ' 뒤:' + (z[:1] or '$')] += 1
            if len(ex) < 25: ex.append(a + '[격자]' + z)
print('언어 모델 재료 행', nline, " '격자' 나온 수:", dict(tot))
print('많이 나온 책 10:', [(b[-40:], n) for b, n in per.most_common(10)])
print('앞뒤 글자:', ctx.most_common(15))
print('예(앞뒤 세 글자):', ex)
# 학습 정답에 다른 빈칸 표시(공백, 간자, □ 등)가 있는지도 본다
oth = collections.Counter()
for v in books.values():
    for t in v:
        for k in ['공백', '빈칸', '간자', '공격', '대두', '□', '(격자)', '[격자]', '<격자>']:
            if k in t: oth[k] += t.count(k)
print('다른 빈칸 표시 후보:', dict(oth))
