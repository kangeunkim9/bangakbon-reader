# 원문 이미지와 책 전체 정답(.txt)만 있는 작품을 행 단위 학습 자료로 만드는 스크립트(Colab).
# 쓰는 법: python3 prep_book_lines.py [작품 폴더 ...]
#   폴더를 주지 않으면 드라이브 '2_학습용_행자료/작품_원문정답' 안의 작품 폴더를 모두 만든다.
#   작품 폴더 꼴은 검증용 작품과 같다(맨 위 정답 .txt, 원문 PDF·이미지). 폴더 이름에 '필사본'이 있으면 필사본 방식으로 면을 나눈다.
# 하는 일
#   1) 사이트와 같은 방식으로 면을 나누고 행을 자른 뒤, 지금 사이트 모델(p1)로 읽는다(언어 모델 보정 포함).
#   2) 책 전체 판독문을 정답과 글자 단위로 맞춰(편집 거리 정렬) 행마다 정답 조각을 붙인다.
#   3) 판독과 정답 조각이 너무 다른 행(행 자르기 잘못, 정답 범위 밖 면 등)은 뺀다: 글자 오류율 35% 넘거나 정답 4자 미만.
#   4) 결과를 '2_학습용_행자료/book_lines.zip'(행 그림 + lines.jsonl: img, text, book, cer)으로 저장한다.
#      train_svtrv2_pilsa.py가 이 묶음을 읽어 필사본 학습에 섞는다.
# 정답 문장은 이 저장소에 올리지 않는다(드라이브에만 둔다).
import os, sys, re, io, json, glob, zipfile, unicodedata, requests
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
if 'E' not in globals() or 'read_gt' not in globals().get('E', {}):
    E = {'__name__': 'evb_lines'}; exec(requests.get(RAWG + 'training/eval_book.py', timeout=60).text, E)
B, svm, prep_s, torch, np, DEV, beam = E['B'], E['svm'], E['prep_s'], E['torch'], E['np'], E['DEV'], E['beam']
from rapidfuzz.distance import Levenshtein as Lv
TOK = re.compile(E['HG'].pattern + '|〃')
tk = lambda s: TOK.findall(nfc(s))
MAXCER, MINLEN = 0.35, 4


def book_lines(work):
    """작품 폴더 하나 → [(행 그림, 판독, 정답 조각, 오류율)]"""
    name = nfc(os.path.basename(work.rstrip('/')))
    pilsa = '필사본' in name
    gts = sorted((os.path.join(work, f) for f in os.listdir(work) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))), key=E['natkey'])
    G = tk(E['read_gt'](gts))
    split = B['split_spread_paper'] if pilsa else B['split_spread']
    crops, texts = [], []
    for pname, opener in E['pages'](work):
        try: g = opener()
        except Exception as e: print('  못 읽은 면', pname, e); continue
        for im, side, _ in split(g):
            im = B['norm_width'](im)
            try: t, bt, cols = B['segment'](im)[:3]
            except Exception: continue
            if len(cols) < 6: continue
            for a, c in cols:
                cr = im.crop((max(0, a - 3), t, c + 3, bt))
                with torch.no_grad():
                    pr = svm(torch.from_numpy(prep_s(cr))[None].to(DEV)).float()[0]
                s = beam(torch.log(pr.clamp_min(1e-9)).cpu().numpy())
                if len(tk(s)) >= 2: crops.append(cr); texts.append(s)
    # 책 전체 판독을 정답과 맞춰, 판독 글자 위치 → 정답 글자 위치 표를 만든다
    O, cut = [], [0]
    for s in texts: O += tk(s); cut.append(len(O))
    pos = [0] * (len(O) + 1)
    for op in Lv.opcodes(O, G):
        for k in range(op.src_start, op.src_end + 1): pos[k] = op.dest_start + min(k - op.src_start, op.dest_end - op.dest_start)
    out = []
    for k, (cr, s) in enumerate(zip(crops, texts)):
        a, b = pos[cut[k]], pos[cut[k + 1]]
        g, o = G[a:b], O[cut[k]:cut[k + 1]]
        if len(g) < MINLEN: continue
        e = Lv.distance(o, g) / len(g)
        if e <= MAXCER: out.append((cr, ''.join(o), ''.join(g), round(e, 3)))
    print(f'[{name}] 행 {len(crops)}개 중 {len(out)}개 씀 (판독 {len(O)}자 / 정답 {len(G)}자)', flush=True)
    return name, out


if __name__ == '__main__':
    works = [a for a in sys.argv[1:] if os.path.isdir(a)]
    if not works:
        LD = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('2_')][0] + '/작품_원문정답'
        works = sorted(p for p in glob.glob(LD + '/*') if os.path.isdir(p))
    outzip = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('2_')][0] + '/book_lines.zip'
    tmp = '/content/book_lines.zip'; meta = []
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for w in works:
            name, L = book_lines(w)
            tag = re.sub(r'[^0-9A-Za-z가-힣]+', '_', name)[:40]
            for i, (cr, o, g, e) in enumerate(L):
                b = io.BytesIO(); cr.save(b, 'PNG'); fn = f'lines/{tag}_{i:05d}.png'
                z.writestr(fn, b.getvalue()); meta.append({'img': fn, 'text': g, 'book': name, 'cer': e})
        z.writestr('lines.jsonl', '\n'.join(json.dumps(m, ensure_ascii=False) for m in meta))
    import shutil; shutil.copyfile(tmp, outzip)
    print('저장', outzip, len(meta), '행')
