# 한자 병기 창의 성어 사전(web/hj_sy.json)을 만든다. 로컬에서도 Colab에서도 돈다.
# 재료: libhangul의 hanja.txt(BSD-3, Choe Hwanjin. 글자 뜻풀이 hj_hun.json과 같은 출처)에서 4~8음절 한자어와,
#       web/hj_gloss.json(우리말샘 뜻풀이, CC BY-SA 2.0 KR)에 실린 4글자 넘는 한자어.
# 판독문은 옛 표기(고진감ᄅᆡ, 식블감미, 듕양가졀)라 현대 음(고진감래)과 글자가 다르다. 그래서 양쪽을 같은 '열쇠'로 바꿔 맞춘다
# (아래아 → ㅏ, ㆎ → ㅐ, 블·플·믈 → 불·풀·물, 긔 → 기, 디·뎌·됴·듀 → 지·저·조·주, 티·텨 → 치·처, ㅈ·ㅊ·ㅅ 뒤 ㅑ·ㅕ·ㅛ·ㅠ·ㅖ → ㅏ·ㅓ·ㅗ·ㅜ·ㅔ, ㄹ → ㄴ, ㄴ+ㅣ·이중모음 → ㅇ).
# 판독기(hanja.src.html의 syKey)도 똑같이 바꾼다. 둘을 고치면 함께 고친다.
# 검증 작품(유이양문록 등)의 정답은 쓰지 않는다.
# 쓰는 법: python3 training/hj_dict_sy.py [hanja.txt 경로]   (없으면 GitHub에서 받는다) → web/hj_sy.json
import sys, os, re, json, unicodedata, urllib.request
SRC = sys.argv[1] if len(sys.argv) > 1 else None
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'web', 'hj_sy.json')
if SRC: txt = open(SRC, encoding='utf-8').read()
else: txt = urllib.request.urlopen('https://raw.githubusercontent.com/libhangul/libhangul/main/data/hanja/hanja.txt').read().decode('utf-8')

L_D, L_T, L_J, L_C, L_S, L_R, L_N, L_O = 0x1103, 0x1110, 0x110C, 0x110E, 0x1109, 0x1105, 0x1102, 0x110B
YV = {0x1163: 0x1161, 0x1167: 0x1165, 0x116D: 0x1169, 0x1172: 0x116E, 0x1168: 0x1166, 0x1164: 0x1162}   # ㅑㅕㅛㅠㅖㅒ → ㅏㅓㅗㅜㅔㅐ
IY = set(YV) | {0x1175}
def key(s):
    out = []
    for ch in unicodedata.normalize('NFD', unicodedata.normalize('NFC', s)):
        out.append(ord(ch))
    r = []; i = 0
    while i < len(out):
        c = out[i]
        if 0x1100 <= c <= 0x115F:   # 첫소리
            v = out[i + 1] if i + 1 < len(out) else 0
            if v == 0x119E: v = 0x1161           # 아래아
            elif v == 0x11A1: v = 0x1162         # ㆎ
            if c == L_D and v in IY: c = L_J     # 구개음화 되돌리기
            elif c == L_T and v in IY: c = L_C
            if c == L_R: c = L_N                 # ㄹ·ㄴ 두음
            if c == L_N and v in IY: c = L_O
            if c in (L_J, L_C, L_S, 0x110D, 0x110A) and v in YV: v = YV[v]
            if c in (0x1107, 0x1111, 0x1106, 0x1108) and v == 0x1173: v = 0x116E   # 블·플·믈 → 불·풀·물
            if c != L_O and v == 0x1174: v = 0x1175                                 # 긔·싀 → 기·시
            r.append(chr(c));
            if v: r.append(chr(v)); i += 2
            else: i += 1
            continue
        if c == 0x119E: c = 0x1161
        elif c == 0x11A1: c = 0x1162
        r.append(chr(c)); i += 1
    return unicodedata.normalize('NFC', ''.join(r))

HZ = re.compile(r'^[\u3400-\u9fff\uf900-\ufaff]+$')
SY = {}
for line in txt.splitlines():
    if not line or line.startswith('#'): continue
    p = line.split(':')
    if len(p) < 2: continue
    rd, hz = p[0].strip(), p[1].strip()
    if not (4 <= len(rd) <= 8) or not re.fullmatch(r'[가-힣]+', rd) or not HZ.match(hz) or len(hz) != len(rd): continue
    hz = unicodedata.normalize('NFC', hz)
    k = key(rd); lst = SY.setdefault(k, [])
    if hz not in lst: lst.append(hz)
# 같은 열쇠에 한자가 여럿이면: 우리말샘에 실린 것(web/hj_gloss.json)을 앞에, 알려진 오류는 뒤로
GLD = json.load(open(os.path.join(os.path.dirname(OUT), 'hj_gloss.json'), encoding='utf-8')); GL = set(GLD)
# 우리말샘 뜻풀이가 있는 4글자 넘는 한자어(표제어 = 현대 음)도 넣는다(libhangul에 없는 盡善盡美 같은 것)
for hz, ents in GLD.items():
    if len(hz) < 4 or not HZ.match(hz): continue
    for e in ents:
        rd = re.sub(r'[^가-힣]', '', e[0])
        if len(rd) == len(hz):
            l = SY.setdefault(key(rd), [])
            if hz not in l: l.append(hz)
BAD = {'糟糠之處'}
# 같은 음에 한자가 여럿일 때 국어사전 표제를 직접 고른다(血氣方剛: 論語 季氏, 洞洞燭燭: 공경하고 삼가 조심함)
PREFER = {'혈기방강': '血氣方剛', '동동촉촉': '洞洞燭燭'}   # 洞洞燭燭: 공경하고 삼가 조심함
for rd, hz in PREFER.items():
    l = SY.setdefault(key(rd), [])
    if hz in l: l.remove(hz)
    l.insert(0, hz)
for k, l in SY.items():
    first = l[0] if any(k == key(r) for r in PREFER) else None
    l.sort(key=lambda h: (h != first, h in BAD, h not in GL))
json.dump({k: (v[0] if len(v) == 1 else v) for k, v in sorted(SY.items())}, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('성어 열쇠', len(SY), '→', OUT, os.path.getsize(OUT) // 1024, 'KB')
for t in ['진션진미', '혈긔방강', '고진감ᄅᆡ', '식블감미', '듕양가졀', '죠강지쳐', 'ᄉᆞ즉동혈', '결쵸보은', '혈긔방강', '구뎡단심']:
    print(t, key(t), SY.get(key(t)))
