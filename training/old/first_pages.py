# 학습용 원문+정답 작품 가운데 필사본(판종미상 포함)마다 본문 첫 면을 골라 한 장짜리 모음 그림을 만든다(Colab, 드라이브 연결 후).
# 쓰는 법: python3 first_pages.py   → 기록/필사본_첫면/ 에 작품별 그림과 모음(_모음.jpg), 목록(_목록.txt)
# 본문 첫 면 고르기: 맨 첫 면(표지)과 색표가 찍힌 면을 건너뛰고, 먹 비율이 알맞고 좁은 세로 글줄이 8줄 넘게 위아래로 길게 찬 첫 면.
# 육상궁묘현의(127)는 2쪽짜리라 학습 행이 0이어서 뺀다.
# 여러 권으로 된 작품은 첫 권(이름 순서 첫 파일)에서 고른다. 이름이 '_'로 시작하는 하위 폴더는 보지 않는다.
import os, re, glob, unicodedata, io
import numpy as np, fitz
from PIL import Image, ImageDraw
N = lambda s: unicodedata.normalize('NFC', s)
natkey = lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', N(s))]
R = '/content/drive/MyDrive/방각본_판독기'
LD = [d for d in glob.glob(R + '/*') if N(os.path.basename(d)).startswith('2_')][0] + '/작품_원문정답'
REC = [d for d in glob.glob(R + '/*') if N(os.path.basename(d)) == '기록']
OUT = (REC[0] if REC else R + '/기록') + '/필사본_첫면'; os.makedirs(OUT, exist_ok=True)
IMG = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')


def page_iter(work):
    fs = sorted((os.path.join(d, f) for d, _, fn in os.walk(work) for f in fn
                 if not any(p.startswith('_') for p in os.path.relpath(d, work).split(os.sep) if p != '.')),
                key=lambda p: natkey(os.path.relpath(p, work)))
    fs = [f for f in fs if f.lower().endswith(('.pdf',) + IMG)]
    for f in fs:
        if f.lower().endswith('.pdf'):
            doc = fitz.open(f)
            for i in range(min(len(doc), 30)):
                pix = doc[i].get_pixmap(matrix=fitz.Matrix(1.2, 1.2))
                yield f'{os.path.basename(f)} {i + 1}쪽', Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
        else:
            yield os.path.basename(f), Image.open(f).convert('RGB')


def looks_body(im):
    hsv = np.asarray(im.convert('HSV').resize((300, int(300 * im.height / im.width))))
    if ((hsv[..., 1] > 130) & (hsv[..., 2] > 80)).mean() > .004: return False   # 색표(컬러 차트)가 찍힌 면은 표지·뒷면
    g = np.asarray(im.convert('L').resize((600, int(600 * im.height / im.width))), np.float32)
    h, w = g.shape; g = g[int(h * .08):int(h * .92), int(w * .05):int(w * .95)]
    t = g.mean() - 1.2 * g.std(); ink = g < min(t, 150)
    f = ink.mean()
    if not .02 < f < .30: return False
    col = ink.mean(0); on = np.r_[False, col > max(.04, col.mean() * .6), False]
    st = np.flatnonzero(~on[:-1] & on[1:]); en = np.flatnonzero(on[:-1] & ~on[1:])
    narrow = [(e - b) for b, e in zip(st, en) if .004 * g.shape[1] <= e - b <= .06 * g.shape[1]]
    rows = ink.mean(1); filled = (rows > .02).mean()               # 글줄이 위아래로 길게 차 있어야 본문(표지 제목은 짧다)
    return len(narrow) >= 8 and filled > .45


works = sorted((p for p in glob.glob(LD + '/*') if os.path.isdir(p) and re.search('필사본|판종미상', N(os.path.basename(p))) and not re.match(r'127\.', N(os.path.basename(p)))),
               key=lambda p: natkey(os.path.basename(p)))
thumbs, lines = [], []
for k, w in enumerate(works, 1):
    name = N(os.path.basename(w)); pick = None
    for n, (pname, im) in enumerate(page_iter(w)):
        if n > 0 and looks_body(im): pick = (pname, im); break   # 맨 첫 면은 대개 표지라 건너뜀
        if n >= 40: break
    if not pick: lines.append(f'{k:02d}  {name}  (본문 면을 못 찾음)'); continue
    pname, im = pick
    im.thumbnail((1400, 1400)); im.save(f'{OUT}/{k:02d}_{name[:30]}.jpg', quality=85)
    t = im.copy(); t.thumbnail((560, 560)); thumbs.append((k, t))
    lines.append(f'{k:02d}  {name}  ←  {pname}'); print(lines[-1], flush=True)
open(f'{OUT}/_목록.txt', 'w').write('\n'.join(lines) + '\n')
cols = 4; cw, ch = 580, 600; rows = (len(thumbs) + cols - 1) // cols
sheet = Image.new('RGB', (cols * cw, rows * ch), 'white'); d = ImageDraw.Draw(sheet)
for i, (k, t) in enumerate(thumbs):
    x, y = (i % cols) * cw + 10, (i // cols) * ch + 30
    sheet.paste(t, (x, y)); d.rectangle((x, y - 28, x + 54, y - 2), fill='black'); d.text((x + 8, y - 24), f'{k:02d}', fill='white')
sheet.save(f'{OUT}/_모음.jpg', quality=80)
print('저장', OUT, len(thumbs), '작품', flush=True)
