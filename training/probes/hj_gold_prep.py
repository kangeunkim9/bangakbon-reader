# 새 한자 병기 기준(2026-12-18, AGENTS.md)으로 사람이 정답을 달 작업용 본문을 만든다.
# Colab에서: exec(requests.get(RAW + 'training/probes/hj_gold_prep.py').text)
# 재료: 검증 작품 유이양문록 권11의 장서각 전사(8_검증용_작품/완성본/126. 유이양문록_필사본_장서각/정답/정답_권11.txt).
#   사전·학습에 넣지 않은 작품이라 병기 시험에 쓸 수 있다. 결과도 드라이브에만 둔다(저장소에 넣지 않음).
# 하는 일: 장서각 병기 '(漢字)'와 교정 표시를 걷어 내고, 면(<1a> 등) 단위로 묶어 2천 자 안팎씩 나눈다.
#   예전 병기를 보여 주면 거기에 끌리므로 작업본에는 한자를 남기지 않는다.
# 결과: 기록/한자병기_새기준_정답작업/유이양문록_권11_작업_<n>.txt 와 안내.txt
import os, re, glob, unicodedata
try:
    import hypua2jamo
except ImportError:
    import subprocess; subprocess.run('pip -q install hypua2jamo', shell=True); import hypua2jamo

SRC = glob.glob('/content/drive/MyDrive/방각본_판독기/8_검증용_작품/*/126*/정답/정답_권11.txt')[0]
OUT = '/content/drive/MyDrive/방각본_판독기/기록/한자병기_새기준_정답작업'
PART = globals().get('HG_PART', 2000)   # 한 파일의 글자 수(띄어쓰기 빼고) 어림
HZ = r'[㐀-鿿豈-﫿\U00020000-\U0002ffff]'

b = open(SRC, 'rb').read()
for enc in ('utf-8', 'utf-16', 'cp949'):
    try:
        t = b.decode(enc); break
    except UnicodeDecodeError:
        pass
t = unicodedata.normalize('NFC', hypua2jamo.translate(t, composed=True))


def clean(s):
    s = re.sub(r'\((' + HZ + r'|\s)+\)', '', s)   # 병기 걷기
    s = re.sub(r'\{[^{}]*\}', '', s)              # 지운 글자 표시
    s = re.sub(r'\[[^\[\]]*\]', '', s)            # 교정 제안(원문 표기를 그대로 둠)
    s = s.replace('《', '').replace('》', '').replace('＆', '')
    s = re.sub(r'[ \t]+', ' ', s).strip()
    # 장서각 전사는 인명 표시를 걷은 자리에 빈칸이 남아 '뎡부인 의'처럼 조사가 떨어져 있다. 조사를 앞말에 붙인다
    # ('이'는 '이 날'의 '이'와 가를 수 없어 그대로 둔다)
    s = re.sub(r'(?<=\S) (의|ᄋᆡ|을|를|ᄋᆞᆯ|ᄅᆞᆯ|과|와|은|는|ᄂᆞᆫ|으로|로|긔|ᄭᅴ|도|이며|이라|ᄭᅴ셔|긔셔|다려|ᄃᆞ려)(?=[\s”,.!?]|$)', r'\1', s)
    return re.sub(r'([“‘]) ', r'\1', s)


lines = t.splitlines()
title = clean(lines[0]) if lines and not lines[0].startswith('<') else ''
faces, cur = [], None
for ln in lines:
    m = re.match(r'^<(\d+[ab])>$', ln.strip())
    if m:
        cur = [m.group(1), []]; faces.append(cur); continue
    if cur is not None and ln.strip(): cur[1].append(clean(ln))
n_ = lambda s: len(re.sub(r'\s', '', s))
parts, buf = [], []
for f in faces:
    buf.append(f)
    if sum(n_(' '.join(x[1])) for x in buf) >= PART: parts.append(buf); buf = []
if buf: parts.append(buf)
os.makedirs(OUT, exist_ok=True)
for i, p in enumerate(parts, 1):
    body = '\n'.join(f'<{k}>\n' + ' '.join(v) for k, v in p)
    open(f'{OUT}/유이양문록_권11_작업_{i}.txt', 'w', encoding='utf-8').write(body + '\n')
    print(f'작업_{i}: {p[0][0]}~{p[-1][0]} 면 {len(p)}개, {sum(n_(" ".join(v)) for _, v in p)}자')
GUIDE = """유이양문록 권11 한자 병기 정답 만들기 (새 기준, 2026-12-18)

1. 판독기 한자 병기 창을 엽니다: https://kangeunkim9.github.io/bangakbon-reader/hanja.html
2. '작업_n.txt'의 글을 모두 복사해 '글 넣기' 칸에 붙여 넣고, '판독기 사전으로만 달기'를 고릅니다.
   (이 작품은 시험용이라 LLM으로 보내지 않습니다.)
3. 미리 달린 것(초록)과 후보(파란 점선)를 하나하나 보고 아래 기준대로 켜고 끕니다. 사전이 못 잡은 말은
   '고칠 내용' 칸에 '표기 → 漢字'로 적어 답니다. 기계가 단 것을 믿지 말고 기준으로만 판단해 주세요.
4. 다 했으면 '병기한 글 저장(.txt)'으로 저장해 파일 이름 끝에 본인 이름을 붙여 보내 주세요.
   <1a> 같은 면 표시는 지우지 말아 주세요.

다는 말: 지명·국가명, 역사적·제도적 뜻이 있는 관직명, 사자성어·관용적 한자 표현, 고사·전고(글자 수와 관계없이),
  연호·왕조명, 문헌명·작품명, 역사적 제도와 의례를 나타내는 어려운 말, 한자를 달아야 뜻이 분명해지는 말
달지 않는 말: 인명(자·호 포함), 부인·쇼져·공ᄌᆞ 같은 호칭, 승샹·장군 같은 익숙한 관직명, 부모·혼인·은혜 같은
  쉬운 한자어, 단독 성씨와 성씨+호칭(뉴공·니부인 등), 관용적 뜻이 없는 한자어의 단순한 나열, 고유어·조사·어미
- 같은 말이라도 문맥에 따라 쓰임이 다르면 따로 판단합니다.
- 송·명 같은 한 글자 나라 이름은 나라를 가리킬 때만 답니다.
- 한자를 확정하기 어려우면 달지 않습니다.
- 같은 낱말은 파일 안에서 처음 나올 때만 답니다.
"""
open(f'{OUT}/안내.txt', 'w', encoding='utf-8').write(GUIDE)
print('저장', OUT, '/ 면', len(faces), '개, 파일', len(parts), '개')
