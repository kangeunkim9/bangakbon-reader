# 검증 작품 정답 파일을 손으로 정한 대로 고치는 셀(Colab). 모델은 쓰지 않는다.
# 쓰는 법: GE_OPS = '기록/정답_손수정_2026-12-15.json'; GE_DRY = True; exec(requests.get(RAW + 'training/probes/gt_edit.py').text)  ← 미리 보기
#          GE_DRY = False 로 다시 돌리면 고친다.
# GE_OPS: 드라이브 '방각본_판독기' 아래 JSON 파일 경로(또는 목록 자체). 한 항목은
#   {"work": "23", "file": "정답_권01.txt", "find": "고칠 자리의 글(정답 파일에서 그대로)", "replace": "바꿀 글", "why": "까닭"}
#   find는 정답 파일에서 꼭 한 곳만 나와야 한다(옛 한컴 코드(PUA) 파일은 풀어 쓴 글로 찾고, 넣는 글은 같은 코드로 바꿔 넣는다).
#   정답 문장이 들어 있으므로 GE_OPS 파일은 드라이브에만 두고 저장소에 넣지 않는다.
# 고치기 전 원본은 '8_검증용_작품/_정답_원본_<날짜>/'에 같은 폴더 구조로 복사해 둔다(이미 있으면 그대로 둔다).
# 기록: '기록/정답_손수정_반영_<시각>.json'
import os, re, json, glob, shutil, datetime, unicodedata
nfc = lambda s: unicodedata.normalize('NFC', s)
ROOT = globals().get('GE_ROOT', '/content/drive/MyDrive/방각본_판독기')
VD = glob.glob(ROOT + '/8_*')[0]
DRY = globals().get('GE_DRY', True)
try: import hypua2jamo
except ImportError:
    import subprocess, sys; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hypua2jamo'], check=False); import hypua2jamo
HG = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|[가-힣]')
REV = {}
for cp in range(0xE000, 0xF900):
    d = hypua2jamo.translate(chr(cp), composed=True)
    if d != chr(cp): REV.setdefault(nfc(d), chr(cp))
pua_encode = lambda s: ''.join(REV.get(t, t) for t in re.findall(HG.pattern + '|.', nfc(s), flags=re.S))

def view(raw):
    """PUA를 풀어 쓴 글(NFC)과, 그 글의 각 위치가 원래 글 어디인지 목록"""
    out, pos = [], []
    for i, ch in enumerate(raw):
        d = hypua2jamo.translate(ch, composed=True) if '' <= ch <= '' else ch
        d = nfc(d); out.append(d); pos += [i] * len(d)
    pos.append(len(raw)); return ''.join(out), pos

def read_raw(path):
    b = open(path, 'rb').read()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'): return b.decode('utf-16'), 'utf-16'
    if b[:3] == b'\xef\xbb\xbf': return b[3:].decode('utf-8'), 'utf-8-sig'
    try: return b.decode('utf-8'), 'utf-8'
    except UnicodeDecodeError: return b.decode('cp949'), 'cp949'

def find_work(n):
    c = [d for d in glob.glob(VD + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))
         and not nfc(os.path.basename(os.path.dirname(d))).startswith('_')]
    return c[0] if c else None

OPS = globals().get('GE_OPS', [])
if isinstance(OPS, str): OPS = json.load(open(os.path.join(ROOT, OPS), encoding='utf-8'))
stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M'); BK = VD + f'/_정답_원본_{stamp[:10]}'
by_file, LOG = {}, []
for k, op in enumerate(OPS):
    w = find_work(str(op['work']))
    if not w: LOG.append({**op, '결과': '작품 폴더 없음'}); continue
    by_file.setdefault(os.path.join(w, op['file']), []).append((k, op))
for path, ops in by_file.items():
    if not os.path.exists(path):
        for k, op in ops: LOG.append({**op, '결과': '정답 파일 없음'})
        continue
    raw, enc = read_raw(path); pua = bool(re.search('[-]', raw)); n_ok = 0
    for k, op in ops:
        v, pos = view(raw); f = nfc(op['find']); hits = [m.start() for m in re.finditer(re.escape(f), v)]
        if len(hits) != 1:
            LOG.append({**op, '결과': f'찾은 곳 {len(hits)}곳(한 곳이어야 함)'}); print('  못 고침', op['work'], op['file'], f'찾은 곳 {len(hits)}', '|', f[:30]); continue
        a, b = pos[hits[0]], pos[hits[0] + len(f)]
        rep = pua_encode(op['replace']) if pua else nfc(op['replace'])
        print('  고침', op['work'], op['file'], '|', repr(v[max(0, hits[0] - 15):hits[0]]), repr(f[:40]), '→', repr(nfc(op['replace'])[:60]))
        raw = raw[:a] + rep + raw[b:]; n_ok += 1; LOG.append({**op, '결과': '고침' if not DRY else '고칠 수 있음(미리 보기)'})
    if n_ok and not DRY:
        rel = os.path.relpath(path, VD); dst = os.path.join(BK, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst): shutil.copy2(path, dst)
        open(path, 'wb').write(raw.encode('utf-16' if enc == 'utf-16' else enc))
print(f"\n고칠 항목 {len(OPS)}개 중 {sum(1 for x in LOG if x['결과'].startswith('고'))}개", '(미리 보기)' if DRY else '반영함. 원본: ' + BK)
if not DRY:
    os.makedirs(ROOT + '/기록', exist_ok=True)
    json.dump(LOG, open(ROOT + f'/기록/정답_손수정_반영_{stamp}.json', 'w'), ensure_ascii=False, indent=1)
