# 원문 이미지와 책 전체 정답(.txt)만 있는 작품을 행 단위 학습 자료로 만드는 스크립트(Colab).
# 쓰는 법: python3 prep_book_lines.py [작품 폴더 ...]   또는 셀에서 exec(requests.get(RAW + 'training/prep_book_lines.py').text)
#   폴더를 주지 않으면 드라이브 '2_학습용_행자료/작품_원문정답' 안의 작품 폴더를 모두 만든다.
#   작품 폴더 꼴은 검증용 작품과 같다(맨 위 정답 .txt, 원문 PDF·이미지). 폴더 이름에 '필사본'이나 '판종미상'이 있으면 필사본 방식으로 나눈다
#   (펼친 면 나누기와, 판독기와 같은 NDLOCR-Lite 행 찾기 모델로 행 자르기).
#   이름이 '_'로 시작하는 하위 폴더(_빠진_원문 등)의 원문은 쓰지 않는다.
# 하는 일
#   1) 면을 고르게 골라(PB_MAXPAGES, 기본 160면. 여러 책짜리 큰 작품도 책마다 고르게 섞인다) 사이트와 같은 방식으로 행을 자르고
#      판독 모델(PB_TAG, 기본 p5)로 읽는다(언어 모델 보정 포함).
#   2) 면마다 판독문이 정답의 어디에 해당하는지 찾고(앞뒤가 자유로운 편집 거리), 그 구간과 글자 단위로 맞춰 행마다 정답 조각을 붙인다.
#      정답이 책 일부만 덮어도(여러 권 중 몇 권만 정답이 있는 작품) 정답이 없는 면은 맞지 않아 저절로 빠진다.
#   3) 판독과 정답 조각이 너무 다른 행은 뺀다: 글자 오류율 35% 넘거나 정답 4자 미만. 면 전체가 50% 넘게 다르면 그 면을 뺀다.
#   4) 작품마다 '2_학습용_행자료/book_lines_parts/<작품>.zip'에 저장하고(끊겨도 다시 돌리면 이어서 한다),
#      끝에 모두 합쳐 '2_학습용_행자료/book_lines.zip'(행 그림 + lines.jsonl: img, text, book, cer)을 만든다.
#      train_svtrv2_pilsa.py가 이 묶음을 읽어 학습에 섞는다.
#   PB_REDO=True면 저장된 작품도 다시 만든다(PB_SINCE=유닉스 시각을 주면 그 뒤에 만든 묶음은 그대로 두고 이어서 한다). PB_ONLY='필사본|판종미상'처럼 주면 이름이 맞는 작품만 (다시) 만든다(합치기는 모두).
# 정답 문장은 이 저장소에 올리지 않는다(드라이브에만 둔다).
import os, sys, re, io, json, glob, time, zipfile, shutil, unicodedata, requests
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
TAG = globals().get('PB_TAG', 'p5'); MAXPAGES = globals().get('PB_MAXPAGES', 160); REDO = globals().get('PB_REDO', False)
if 'E' not in globals() or 'read_gt' not in globals().get('E', {}) or E.get('_tag') != TAG:
    _src = requests.get(RAWG + 'training/eval_book.py', timeout=60).text
    _src = _src.replace("'/1_모델/svtrv2_model_p1.pt'", f"'/1_모델/svtrv2_model_{TAG}.pt'")
    E = {'__name__': 'evb_lines'}; exec(_src, E); E['_tag'] = TAG
B, svm, prep_s, torch, np, DEV, beam = E['B'], E['svm'], E['prep_s'], E['torch'], E['np'], E['DEV'], E['beam']
from rapidfuzz.distance import Levenshtein as Lv
TOK = re.compile(E['HG'].pattern + '|〃')
tk = lambda s: TOK.findall(nfc(s))
MAXCER, MINLEN, PAGECER = 0.35, 4, 0.5
LD = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('2_')][0]
PARTS = LD + '/book_lines_parts'


def locate(O, Gi):
    """판독 글자 번호 O가 정답 Gi 어디에 가장 잘 맞는지(앞뒤가 자유로운 편집 거리). (시작, 끝, 거리)"""
    m = len(Gi); idx = np.arange(m + 1)
    D = np.zeros(m + 1, np.int64); S = idx.copy()
    for o in O:
        sub = D[:-1] + (Gi != o); dl = D[1:] + 1
        T = np.empty(m + 1, np.int64); TS = np.empty(m + 1, np.int64)
        T[0] = D[0] + 1; TS[0] = S[0]
        pick = sub <= dl
        T[1:] = np.where(pick, sub, dl); TS[1:] = np.where(pick, S[:-1], S[1:])
        v = T - idx; mn = np.minimum.accumulate(v)
        pos = np.maximum.accumulate(np.where(v == mn, idx, 0))
        D = mn + idx; S = TS[pos]
    e = int(np.argmin(D)); return int(S[e]), e, int(D[e])


def book_lines(work):
    """작품 폴더 하나 → [(행 그림, 판독, 정답 조각, 오류율)]"""
    name = nfc(os.path.basename(work.rstrip('/')))
    pilsa = '필사본' in name or '판종미상' in name   # 판종미상(19 별주부전 등)은 필사본으로 본다
    gts = sorted((os.path.join(work, f) for f in os.listdir(work) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))), key=E['natkey'])
    G = tk(E['read_gt'](gts))
    voc = {}; Gi = np.array([voc.setdefault(c, len(voc)) for c in G], np.int64)
    split = B['split_spread_paper'] if pilsa else B['split_spread']
    P = [p for p in E['pages'](work) if not any(x.startswith('_') for x in p[0].split('/')[:-1])]
    if MAXPAGES and len(P) > MAXPAGES:
        P = [P[int(i)] for i in np.linspace(0, len(P) - 1, MAXPAGES).round().astype(int)]
    out, npage, t0 = [], 0, time.time()
    for n, (pname, opener) in enumerate(P):
        try: g = opener()
        except Exception as e: print('  못 읽은 면', pname, e); continue
        if pilsa: faces = [x[2] for x in B['pilsa_faces'](g)]   # 필사본: 판독기와 같은 행 찾기 모델로 자른 행
        else:
            faces = []
            for im, side, _ in split(g):
                im = B['norm_width'](im)
                try: t, bt, cols = B['segment'](im)[:3]
                except Exception: continue
                faces.append([im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols])
        for face in faces:
            if len(face) < 6: continue
            crops, texts = [], []
            for cr in face:
                with torch.no_grad():
                    pr = svm(torch.from_numpy(prep_s(cr))[None].to(DEV)).float()[0]
                s = beam(torch.log(pr.clamp_min(1e-9)).cpu().numpy())
                if len(tk(s)) >= 2: crops.append(cr); texts.append(s)
            O, cut = [], [0]
            for s in texts: O += tk(s); cut.append(len(O))
            if len(O) < 30: continue
            a0, b0, d = locate(np.array([voc.get(c, -1) for c in O], np.int64), Gi)
            if d / len(O) > PAGECER: continue                      # 정답에 없는 면(표지, 정답이 없는 권 등)
            Gw = G[a0:b0]; pos = [0] * (len(O) + 1)
            for op in Lv.opcodes(O, Gw):
                for k in range(op.src_start, op.src_end + 1): pos[k] = op.dest_start + min(k - op.src_start, op.dest_end - op.dest_start)
            npage += 1
            for k, (cr, s) in enumerate(zip(crops, texts)):
                g, o = Gw[pos[cut[k]]:pos[cut[k + 1]]], O[cut[k]:cut[k + 1]]
                if len(g) < MINLEN: continue
                e = Lv.distance(o, g) / len(g)
                if e <= MAXCER: out.append((cr, ''.join(o), ''.join(g), round(e, 3)))
        if (n + 1) % 20 == 0: print(f'  {n + 1}/{len(P)}면, 맞은 면 {npage}, 행 {len(out)} ({time.time() - t0:.0f}초)', flush=True)
    print(f'[{name}] 고른 면 {len(P)}개 중 정답과 맞은 면 {npage}개, 쓴 행 {len(out)}개 (정답 {len(G)}자)', flush=True)
    return name, out


def save_part(name, L):
    os.makedirs(PARTS, exist_ok=True)
    tag = re.sub(r'[^0-9A-Za-z가-힣]+', '_', name)[:40]; tmp = f'/content/part_{tag}.zip'; meta = []
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for i, (cr, o, g, e) in enumerate(L):
            b = io.BytesIO(); cr.save(b, 'PNG'); fn = f'lines/{tag}_{i:05d}.png'
            z.writestr(fn, b.getvalue()); meta.append({'img': fn, 'text': g, 'book': name, 'cer': e})
        z.writestr('lines.jsonl', '\n'.join(json.dumps(m, ensure_ascii=False) for m in meta))
    shutil.copyfile(tmp, f'{PARTS}/{tag}.zip'); os.remove(tmp)
    return f'{PARTS}/{tag}.zip'


def part_path(work):
    return f"{PARTS}/{re.sub(r'[^0-9A-Za-z가-힣]+', '_', nfc(os.path.basename(work.rstrip('/'))))[:40]}.zip"


def merge(works):
    tmp, meta, n = '/content/book_lines.zip', [], {}
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z:
        for w in works:
            p = part_path(w)
            if not os.path.exists(p): print('  묶음 없음(건너뜀):', nfc(os.path.basename(w))); continue
            with zipfile.ZipFile(p) as zp:
                for m in (json.loads(l) for l in zp.read('lines.jsonl').decode().splitlines() if l.strip()):
                    z.writestr(m['img'], zp.read(m['img'])); meta.append(m); n[m['book']] = n.get(m['book'], 0) + 1
        z.writestr('lines.jsonl', '\n'.join(json.dumps(m, ensure_ascii=False) for m in meta))
    out = LD + '/book_lines.zip'
    if os.path.exists(out) and not os.path.exists(LD + '/book_lines_old.zip'): shutil.copyfile(out, LD + '/book_lines_old.zip')
    shutil.copyfile(tmp, out)
    for b, c in sorted(n.items(), key=lambda x: -x[1]): print(f'  {c:6d}행  {b}')
    print('저장', out, len(meta), '행', flush=True)


if __name__ == '__main__' or 'PB_RUN' in globals():
    works = [a for a in sys.argv[1:] if os.path.isdir(a)] if __name__ == '__main__' else []
    if not works: works = sorted(p for p in glob.glob(LD + '/작품_원문정답/*') if os.path.isdir(p))
    allw = works
    if globals().get('PB_ONLY'): works = [w for w in works if re.search(PB_ONLY, nfc(os.path.basename(w)))]   # 예: PB_ONLY='필사본|판종미상'
    for w in works:
        if os.path.exists(part_path(w)) and (not REDO or os.path.getmtime(part_path(w)) >= globals().get('PB_SINCE', 1e18)):
            print('이미 있음:', nfc(os.path.basename(w))); continue   # PB_SINCE(유닉스 시각): 이 시각 뒤에 다시 만든 묶음은 건너뛴다(끊긴 뒤 이어 하기)
        name, L = book_lines(w)
        print('  저장', save_part(name, L), flush=True)
    merge(allw)
