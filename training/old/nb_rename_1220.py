# 2026-12-20 저장소·드라이브 폴더 이름을 바꾼 뒤, 드라이브의 Colab 노트북 셀에 남은 예전 이름을 고친다(Colab 셀에서 exec).
#   방각본_판독기 → 고소설_판독기, kangeunkim9/bangakbon-reader → kangeunkim9/gososeol-reader
#   판독 서버 주소(...bangakbon-reader-reader-web...)와 브라우저 저장소 열쇠는 일부러 그대로 둔다.
# NB_DO=False면 미리 보기만. NB_SKIP=['노트북 이름', ...]은 건드리지 않는다(지금 열어 둔 노트북은 Colab이 덮어쓰므로 빼고, 다른 노트북에서 따로 고친다).
# 셀 코드(source)만 고치고 출력은 그대로 둔다.
import os, json, unicodedata
DO = globals().get('NB_DO', False)
SKIP = set(unicodedata.normalize('NFC', x) for x in globals().get('NB_SKIP', []))
ONLY = set(unicodedata.normalize('NFC', x) for x in globals().get('NB_ONLY', []))
DIRS = ['/content/drive/MyDrive/Colab Notebooks', '/content/drive/MyDrive/고소설_판독기', '/content/drive/MyDrive']
REP = [('방각본_판독기', '고소설_판독기'), ('kangeunkim9/bangakbon-reader', 'kangeunkim9/gososeol-reader'),
       ('kangeunkim9.github.io/bangakbon-reader', 'kangeunkim9.github.io/gososeol-reader')]
def fix(s):
    n = 0
    for a, b in REP:
        n += s.count(a); s = s.replace(a, b)
    return s, n
seen, tot, files = set(), 0, 0
print('== ' + ('실제로 고침' if DO else '미리 보기'))
for d in DIRS:
    if not os.path.isdir(d): continue
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f); nf = unicodedata.normalize('NFC', f)
        if not os.path.isfile(p) or p in seen: continue
        if not (f.endswith('.ipynb') or (d.endswith('Colab Notebooks') and os.path.getsize(p) > 0)): continue
        seen.add(p)
        if nf in SKIP or (ONLY and nf not in ONLY): continue
        try: nb = json.load(open(p, encoding='utf-8'))
        except Exception: continue
        n = 0
        for c in nb.get('cells', []):
            src = c.get('source', '')
            if isinstance(src, list):
                new = []
                for line in src:
                    t, k = fix(line); new.append(t); n += k
                c['source'] = new
            else:
                c['source'], k = fix(src); n += k
        if not n: continue
        files += 1; tot += n
        print(f'  {nf}  ({d.split("/")[-1]})  {n}곳')
        if DO:
            json.dump(nb, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(f'== 노트북 {files}개, {tot}곳' + ('' if DO else ' (미리 보기, 아직 안 고침)'))
