# 드라이브 정리 2 (2026-12-19, 저장소 주인 허락). TIDY_DO=False면 미리 보기만.
# 지우는 것은 드라이브 휴지통으로 간다(30일 안에 되살릴 수 있음).
import os, glob, json, shutil, time, unicodedata
NB = '/content/drive/MyDrive/Colab Notebooks'
ROOT = '/content/drive/MyDrive/방각본_판독기'
DO = globals().get('TIDY_DO', False)
out = []
def say(s): out.append(s); print(s)
say('== ' + ('실제로 함' if DO else '미리 보기'))

# 1. 빈 노트북
for n in ['Untitled', 'Untitled (1)', 'Untitled (2)', 'Untitled6.ipynb', 'Untitled9.ipynb', 'Untitled11.ipynb']:
    p = os.path.join(NB, n)
    if os.path.isfile(p) and os.path.getsize(p) < 400:
        say('지움(빈 노트북) ' + n)
        if DO: os.remove(p)
    else:
        say('건너뜀 ' + n + (' (없음)' if not os.path.exists(p) else ' (비어 있지 않음)'))

# 2. 겹친 노트북: 더 최근에 고친 것을 남김
dup = sorted([os.path.join(NB, f) for f in os.listdir(NB) if '정보흐름_질의' in unicodedata.normalize('NFC', f)], key=os.path.getmtime)
for p in dup:
    say('  %s %d B %s' % (os.path.basename(p), os.path.getsize(p), time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(p)))))
if len(dup) == 2:
    a, b = dup
    if open(a, 'rb').read() == open(b, 'rb').read() or os.path.getsize(b) >= os.path.getsize(a):
        say('지움(겹침, 예전 것) ' + os.path.basename(a))
        if DO: os.remove(a)
    else:
        say('겹친 두 파일 내용이 달라서 남겨 둠(예전 것이 더 큼)')

# 3. 맨 위 흩어진 파일 옮기기
for n, dst in [('경판_판독기_학습_v2.ipynb', NB), ('판독기_대량판독.ipynb', NB), ('_폴더정리_계획.tsv', ROOT + '/기록')]:
    p = os.path.join(ROOT, n)
    if os.path.isfile(p):
        if os.path.exists(os.path.join(dst, n)):
            say('건너뜀(옮길 곳에 같은 이름 있음) ' + n)
            continue
        say('옮김 ' + n + ' → ' + dst.replace('/content/drive/MyDrive/', ''))
        if DO: shutil.move(p, os.path.join(dst, n))

# 5. 창구 시험 면
for d in sorted(glob.glob(ROOT + '/7_보내준_면/*/')):
    for f in os.listdir(d):
        p = d + f
        try:
            t = open(p, encoding='utf-8').read() if f.endswith(('.json', '.txt')) else ''
        except Exception:
            t = ''
        if '창구 시험' in t:
            stem = os.path.splitext(f)[0]
            for g in os.listdir(d):
                if g.startswith(stem):
                    say('지움(창구 시험) ' + d.split('/')[-2] + '/' + g)
                    if DO: os.remove(d + g)
print()
try:
    from IPython.display import Javascript, display
    display(Javascript('window.__tidy2=' + json.dumps('\n'.join(out))))
except Exception:
    pass
