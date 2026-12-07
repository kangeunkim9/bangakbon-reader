# 옛한글 사전학습 말뭉치를 만들기 전에 드라이브의 자료 모양을 훑어본다(Colab, 읽기만 함).
# 쓰는 법: import requests; exec(requests.get(RAW + 'training/probes/oldkor_peek.py').text)
import os, re, glob, zipfile, unicodedata, collections
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
def size(p):
    if os.path.isfile(p): return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)
for top in sorted(os.listdir(ROOT)):
    p = os.path.join(ROOT, top)
    print(f'[{nfc(top)}] {size(p)/1e6:.1f}MB')
    if os.path.isdir(p) and nfc(top)[:1] in '2348':
        for s in sorted(os.listdir(p))[:40]:
            q = os.path.join(p, s); print(f'    {nfc(s)}  {size(q)/1e6:.1f}MB')
RAW = ROOT + '/4_말뭉치_비공개/kohico_raw'
for z in sorted(glob.glob(RAW + '/*/*.zip')):
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if not n.endswith('/')]
        ext = collections.Counter(os.path.splitext(n)[1].lower() for n in names)
        print('\n==', nfc(z.split('kohico_raw/')[1]), len(names), '파일', dict(ext))
        for n in names[:5]: print('   ', nfc(n), zf.getinfo(n).file_size)
        txt = [n for n in names if re.search(r'\.(txt|xml|json)$', n, re.I)]
        if txt:
            raw = zf.read(txt[len(txt) // 2])
            for enc in ('utf-8-sig', 'utf-16', 'cp949'):
                try: t = raw.decode(enc); break
                except Exception: t = None
            print('   예시 파일', nfc(txt[len(txt) // 2]), '인코딩', enc)
            print('   ' + (t or '')[:700].replace('\n', '\n   '))
if os.path.exists(RAW + '/목록.json'):
    import json
    rows = json.load(open(RAW + '/목록.json', encoding='utf-8'))
    print('\n목록.json 문서', len(rows), '글자 합', sum(r['글자수'] for r in rows))
    print(collections.Counter((r['판본'] or '(없음)')[:12] for r in rows).most_common(25))
