# 학습에 쓰는 필사본 작품마다 본문 한 면을 뽑아 글씨체 표본을 만든다(Colab). 글은 옮기지 않고 그림만 만든다.
# 결과: 드라이브 방각본_판독기/기록/글씨체_표본/<번호>_<작품>.jpg (긴 변 1600px)
#  - 원문+정답 작품(2_학습용_행자료/작품_원문정답 안의 필사본·판종미상 폴더): 원문 파일의 가운데쯤 면
#  - AI허브 필사본 전체 묶음(aihub_pilsa_lines_all.zip): 가운데 권의 한 면에서 나온 행 그림들을 오른쪽부터 이어 붙임
# AI허브 원자료는 재배포할 수 없으므로 표본은 드라이브 안에서만 본다.
import os, re, io, zipfile, unicodedata, collections
from PIL import Image
import fitz
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
OUT = ROOT + '/기록/글씨체_표본'; os.makedirs(OUT, exist_ok=True)
MAXS = 1600
def save(im, name):
    im = im.convert('RGB'); s = MAXS / max(im.size)
    if s < 1: im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    im.save(f'{OUT}/{name}.jpg', quality=85); print('저장', name, im.size, flush=True)
natkey = lambda s: [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]

# 1) 원문+정답 작품
LD = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('2_')][0]
BD = LD + '/작품_원문정답'
for d in sorted(os.listdir(BD), key=lambda x: natkey(nfc(x))):
    name = nfc(d)
    if not re.search('필사본|판종미상', name): continue
    w = os.path.join(BD, d); files = []
    for dp, dn, fn in os.walk(w):
        if any(nfc(x).startswith('_') for x in os.path.relpath(dp, w).split(os.sep) if x != '.'): continue
        files += [os.path.join(dp, f) for f in fn if f.lower().endswith(('.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff'))]
    files.sort(key=lambda p: natkey(nfc(p)))
    if not files: print('원문 없음', name); continue
    pdfs = [f for f in files if f.lower().endswith('.pdf')]
    try:
        if pdfs:
            doc = fitz.open(pdfs[len(pdfs) // 2]); pg = doc[min(len(doc) - 1, max(2, int(len(doc) * 0.4)))]
            im = Image.open(io.BytesIO(pg.get_pixmap(dpi=150).tobytes('png')))
        else:
            im = Image.open(files[int(len(files) * 0.4)])
        save(im, re.sub(r'[\\/:*?"<>|]', '_', name))
    except Exception as e: print('실패', name, e)

# 2) AI허브 필사본 전체 묶음: 작품마다 가운데 권의 한 면
WORKS = ['완월회맹연', '명행정의록', '화씨충효록', '벽허담관제언록', '엄씨효문청행록', '화정선행록', '유씨삼대록', '대병영렬전', '국조고사', '낙성비룡']
z = zipfile.ZipFile(ROOT + '/3_AI허브_원본/aihub_pilsa/aihub_pilsa_lines_all.zip')
names = [n for n in z.namelist() if n.lower().endswith('.png')]
print('AI허브 행 그림', len(names), flush=True)
for wk in WORKS:
    books = sorted({n.rsplit('/', 1)[0] for n in names if wk in nfc(n)}, key=lambda b: natkey(nfc(b)))
    if wk == '명행정의록': books = [b for b in books if not re.search(r'명행정의록8($|_)', nfc(b))]   # 시험용 권 8은 뺀다
    if not books: print('없음', wk); continue
    b = books[len(books) // 2]
    pages = collections.defaultdict(list)
    for n in names:
        if n.rsplit('/', 1)[0] == b:
            key = n.rsplit('/', 1)[1].rsplit('_', 2)[0]; pages[key].append(n)
    keys = sorted(pages, key=natkey)
    key = max(keys[len(keys) // 3: len(keys) * 2 // 3] or keys, key=lambda k: len(pages[k]))   # 가운데쯤에서 행이 많은 면
    ims = [Image.open(io.BytesIO(z.read(n))).convert('L') for n in sorted(pages[key], key=natkey)]
    H = max(i.height for i in ims); gap = 12; W = sum(i.width for i in ims) + gap * (len(ims) + 1)
    page = Image.new('L', (W, H + 2 * gap), 255); x = W - gap
    for i in ims:   # 세로쓰기: 첫 행이 오른쪽
        x -= i.width; page.paste(i, (x, gap)); x -= gap
    save(page, f'AI허브_{wk}_{nfc(b).split("_")[-1]}')
print('끝:', OUT)
