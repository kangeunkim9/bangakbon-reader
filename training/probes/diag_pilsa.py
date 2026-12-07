# 필사본 검증 작품에서 어디가 왜 틀리는지 나눠 보는 스크립트(Colab). 학습은 하지 않는다.
# 쓰는 법(셀): DG_TAG='p6'; exec(requests.get(RAW + 'training/probes/diag_pilsa.py').text)
#   DG_WORKS(기본 필사본 검증 6종), DG_PAGES(기본 12): eval_set.py와 같은 면을 고른다.
# 하는 일
#   1) 면마다 행을 두 가지로 나눠 같은 모델로 읽는다.
#      - 규칙: eval_set.py·학습 자료(prep_book_lines.py)가 쓰는 먹 분포 방식(B['segment'])
#      - 사이트: 판독기 필사본과 같은 NDLOCR-Lite 행 찾기 모델(펼친 사진 전체에서 찾고 면마다 나눔, 기운 행은 곧게 세움)
#   2) 면을 정답에서 찾고 행마다 정답 조각을 맞춰, 행별 오류를 남긴다.
#   3) 틀린 글자를 나눈다: 행 길이가 정답과 30% 넘게 다르면 '행 나누기', 아니면 '글자 오독'. 자주 틀리는 글자 짝도 센다.
#   4) 정답 원문에 <note>(협주)가 몇 개 있는지 센다(read_gt는 협주를 지우므로, 원문에 협주가 많으면 판독과 어긋난다).
#   결과: 드라이브 '기록/진단_필사본/'에 작품별 행 목록(.tsv), 요약(_요약.json), 오류가 큰 면 그림(행 상자 표시, .jpg).
# 정답 문장은 드라이브에만 남긴다(저장소에 올리지 않는다).
import os, re, io, json, glob, time, collections, unicodedata, requests
import numpy as np
from PIL import Image, ImageDraw
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
DG_TAG = globals().get('DG_TAG', 'p6'); DG_PAGES = globals().get('DG_PAGES', 12)
DG_WORKS = globals().get('DG_WORKS', [110, 117, 149, 150, 96, 23])
OUT = ROOT + '/기록/진단_필사본'; os.makedirs(OUT, exist_ok=True)

_src = requests.get(RAWG + 'training/eval_book.py', timeout=60).text
_src = _src[:_src.index('# ---- 완성본 한꺼번에 ----')]
E = {'__name__': 'diag_' + DG_TAG}
exec(_src.replace("'/1_모델/svtrv2_model_p1.pt'", f"'/1_모델/svtrv2_model_{DG_TAG}.pt'"), E)
B, torch, DEV, Lv, toks = E['B'], E['torch'], E['DEV'], E['Lv'], E['toks']

# ---- 사이트와 같은 필사본 행 찾기(NDLOCR-Lite DEIMv2) ----
import onnxruntime as ort
_lay = b''.join(requests.get(RAWG + f'web/ndl_layout_{i}.wasm', timeout=120).content for i in range(5))
LAY = ort.InferenceSession(_lay, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider'])
def layout_boxes(img):
    """펼친 사진(회색) 전체 → 본문 행 상자 [x0,y0,x1,y1] (page.src.html layoutBoxes와 같음: 800x800 검은 바탕 왼쪽 위에 붙이고, 점수 0.3 넘는 2번 꼬리표)"""
    S = 800; W, H = img.size; m = max(W, H)
    c = Image.new('RGB', (S, S), 'black'); c.paste(img.convert('RGB').resize((round(W * S / m), round(H * S / m)), Image.LANCZOS), (0, 0))
    a = (np.asarray(c, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    o = LAY.run(None, {'images': a.transpose(2, 0, 1)[None].astype(np.float32), 'orig_target_sizes': np.array([[S, S]], np.int64)})
    d = dict(zip([x.name for x in LAY.get_outputs()], o)); k = m / S
    return [(b * k).round().astype(int).tolist() for l, b, sc in zip(d['labels'][0], d['boxes'][0], d['scores'][0]) if sc > 0.3 and int(l) == 2]

def read_crops(crops):
    out = []
    with torch.no_grad():
        for cr in crops:
            pr = E['svm'](torch.from_numpy(E['prep_s'](cr))[None].to(DEV)).float()[0]
            lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy(); k = lp.argmax(-1); m = lp.max(-1)
            out.append((E['greedy'](lp), float(np.exp(m[k > 0]).mean()) if (k > 0).any() else 0.0))
    return out

def rule_crops(im):
    try: t, bt, cols = B['segment'](im)[:3]
    except Exception: return [], []
    return [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols], [(a, t, c, bt) for a, c in cols]

def ndl_crops(im, boxes):
    bs = B['drop_inner'](B['clean_boxes'](boxes, im.size[0], im.size[1])) if boxes else []
    crops = []
    for b in bs:
        x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(im.size[0] - 1, b[2]), min(im.size[1], b[3])
        r = None
        try: r = B['crop_skew'](im.convert('L'), [x0, y0, x1, y1])
        except Exception: r = None
        crops.append(Image.fromarray(r[0]) if r is not None else im.crop((max(0, x0 - 3), y0, x1 + 3, y1)))
    return crops, bs

def locate(O, Gi):
    m = len(Gi); idx = np.arange(m + 1); D = np.zeros(m + 1, np.int64); S = idx.copy()
    for o in O:
        sub = D[:-1] + (Gi != o); dl = D[1:] + 1
        T = np.empty(m + 1, np.int64); TS = np.empty(m + 1, np.int64); T[0] = D[0] + 1; TS[0] = S[0]
        pick = sub <= dl; T[1:] = np.where(pick, sub, dl); TS[1:] = np.where(pick, S[:-1], S[1:])
        v = T - idx; mn = np.minimum.accumulate(v); pos = np.maximum.accumulate(np.where(v == mn, idx, 0))
        D = mn + idx; S = TS[pos]
    e = int(np.argmin(D)); return int(S[e]), e, int(D[e])

def align_lines(texts, GT, Gi, vocab):
    """행 판독들 → 면 오류율, [(판독, 정답 조각, 거리)] (면을 정답에서 찾은 뒤 글자 정렬로 행마다 조각을 붙인다)"""
    O, cut = [], [0]
    for s in texts: O += toks(s); cut.append(len(O))
    if len(O) < 20: return None
    a0, b0, d = locate([vocab.get(c, -1) for c in O], Gi)
    Gw = GT[a0:b0]; pos = [0] * (len(O) + 1)
    for op in Lv.opcodes(O, Gw):
        for k in range(op.src_start, op.src_end + 1): pos[k] = op.dest_start + min(k - op.src_start, op.dest_end - op.dest_start)
    lines = []
    for k in range(len(texts)):
        o, g = O[cut[k]:cut[k + 1]], Gw[pos[cut[k]]:pos[cut[k + 1]]]
        lines.append((''.join(o), ''.join(g), Lv.distance(o, g)))
    return d / max(1, len(Gw)), len(Gw), lines

def find_work(n):
    V = glob.glob(ROOT + '/8_*')[0]
    c = [d for d in glob.glob(V + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    return c[0] if c else None

def gt_files(work):
    fs = [os.path.join(work, f) for f in os.listdir(work) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))]
    return sorted(fs, key=E['natkey'])

def raw_notes(files):
    n = 0
    for f in files:
        b = open(f, 'rb').read()
        for enc in ('utf-8-sig', 'utf-16', 'cp949'):
            try: n += len(re.findall(r'<note', b.decode(enc))); break
            except Exception: pass
    return n

SUMM = {}
for n in DG_WORKS:
    work = find_work(n)
    if not work: print(f'[{n}] 폴더를 못 찾음', flush=True); continue
    name = nfc(os.path.basename(work)); gfs = gt_files(work)
    GT = toks(E['read_gt'](gfs)); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = E['pages'](work); inner = P[1:-1] if len(P) > 4 else P
    pick = sorted({round(i * (len(inner) - 1) / max(1, DG_PAGES - 1)) for i in range(DG_PAGES)}) if len(inner) > DG_PAGES else range(len(inner))
    rows, pages, conf_pairs, t0 = [], [], collections.Counter(), time.time()
    for i in pick:
        pname, opener = inner[i]
        try: g = opener()
        except Exception as ex: print('  못 읽은 면', pname, ex, flush=True); continue
        try: lb = layout_boxes(g)
        except Exception as ex: print('  행 찾기 실패', pname, ex, flush=True); lb = []
        for im0, side, sp in B['split_spread_paper'](g):
            x0 = sp[0] if sp else 0; im = B['norm_width'](im0); sc = im.size[0] / im0.size[0]
            mb = [[round((b[0] - x0) * sc), round(b[1] * sc), round((b[2] - x0) * sc), round(b[3] * sc)] for b in lb if (sp is None or sp[0] <= (b[0] + b[2]) / 2 < sp[1])]
            face = pname + (' ' + side if side else ''); res = {}
            for meth, (crops, boxes) in (('규칙', rule_crops(im)), ('사이트', ndl_crops(im, mb))):
                if len(crops) < 6: res[meth] = None; continue
                rd = read_crops(crops); texts = [t for t, c in rd]
                al = align_lines(texts, GT, Gi, vocab)
                res[meth] = (al, boxes, crops, [c for t, c in rd])
            ok = {m: r for m, r in res.items() if r and r[0] and r[0][0] <= 0.4}
            if not ok: continue
            pg = {'면': face}
            for meth, (al, boxes, crops, confs) in ok.items():
                cer, ng, lines = al; pg[meth] = {'오류율': round(100 * cer, 2), '정답 글자': ng, '행 수': len(lines)}
                for k, (o, gtx, d) in enumerate(lines):
                    L = max(1, len(toks(gtx))); lo = len(toks(o))
                    kind = '' if d == 0 else ('행 나누기' if abs(lo - L) > 0.3 * L else '글자 오독')
                    rows.append({'면': face, '방식': meth, '행': k + 1, '거리': d, '정답 글자': L, '판독 글자': lo, '종류': kind, '확신도': round(confs[k], 3), '판독': o, '정답': gtx})
                    if meth == '사이트' and kind == '글자 오독':
                        for op in Lv.opcodes(toks(o), toks(gtx)):
                            if op.tag == 'replace' and op.src_end - op.src_start == op.dest_end - op.dest_start:
                                for a, b in zip(toks(o)[op.src_start:op.src_end], toks(gtx)[op.dest_start:op.dest_end]): conf_pairs[(b, a)] += 1
            pages.append(pg)
            if '사이트' in ok and ok['사이트'][0][0] > 0.08:   # 오류가 큰 면은 행 상자를 그려 남긴다
                v = im.convert('RGB'); dr = ImageDraw.Draw(v)
                for k, b in enumerate(ok['사이트'][1]):
                    dr.rectangle(b, outline=(220, 0, 0) if k % 2 else (0, 90, 220), width=3); dr.text((b[0] + 3, b[1] - 12), str(k + 1), fill=(220, 0, 0))
                v.thumbnail((1400, 1400)); v.save(f'{OUT}/{n}_{re.sub(r"[^0-9A-Za-z가-힣]+", "_", face)[:40]}.jpg', quality=85)
    def agg(meth):
        ps = [p[meth] for p in pages if meth in p]; ng = sum(p['정답 글자'] for p in ps)
        rs = [r for r in rows if r['방식'] == meth]; tot = sum(r['거리'] for r in rs)
        by = collections.Counter(); [by.update({r['종류']: r['거리']}) for r in rs if r['종류']]
        return {'면': len(ps), '정답 글자': ng, '오류율': round(100 * sum(p['오류율'] * p['정답 글자'] for p in ps) / max(1, ng) / 100, 2),
                '틀린 글자': tot, '종류별 틀린 글자': dict(by)}
    SUMM[name] = {'번호': n, '협주 수(정답 원문)': raw_notes(gfs), '규칙': agg('규칙'), '사이트': agg('사이트'),
                  '자주 틀리는 짝(정답→판독, 사이트 방식)': [[a, b, c] for (a, b), c in conf_pairs.most_common(25)], '걸린 초': round(time.time() - t0)}
    with open(f'{OUT}/{n}_행별.tsv', 'w', encoding='utf-8') as f:
        f.write('면\t방식\t행\t거리\t정답 글자\t판독 글자\t종류\t확신도\t판독\t정답\n')
        for r in rows: f.write('\t'.join(str(r[k]) for k in ['면', '방식', '행', '거리', '정답 글자', '판독 글자', '종류', '확신도', '판독', '정답']) + '\n')
    s = SUMM[name]; print(f"[{n}] {name}: 규칙 {s['규칙']['오류율']}% {s['규칙']['종류별 틀린 글자']} / 사이트 {s['사이트']['오류율']}% {s['사이트']['종류별 틀린 글자']} / 협주 {s['협주 수(정답 원문)']}개 ({s['걸린 초']}초)", flush=True)
    json.dump(SUMM, open(f'{OUT}/_요약.json', 'w'), ensure_ascii=False, indent=1)
print('저장', OUT, flush=True)
