# LLM 비전 모델이 우리 판독 모델보다 필사본 행을 잘 읽는지 시험하려고, 검증 필사본에서 행 그림을 뽑는다(Colab).
# 쓰는 법(셀): LV_N=6; exec(requests.get(RAW + 'training/probes/llm_vision_sample.py').text)   → 행 그림을 화면에 보여 줌(글은 숨김)
#              lv_reveal()   → 같은 행의 정답과 우리 판독(보정 없음·사이트 보정)을 찍음(시험하는 쪽이 다 읽은 뒤에)
# 정답과 원문 그림은 드라이브 '기록/llm_vision/'에만 두고 저장소에는 올리지 않는다.
import requests, datetime
EV_A = globals().get('LV_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
LV_N = globals().get('LV_N', 6); LV_W = [110, 117, 149, 150, 96, 23]
GE = EA['G']; AB = SITE_AB['필사본']
import random; random.seed(1)
from IPython.display import display
OUTD = ROOT + '/기록/llm_vision'; os.makedirs(OUTD, exist_ok=True)

def _lines_of(work):
    GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P; got = []
    for i in sorted({round(j * (len(inner) - 1) / 5) for j in range(6)}):
        try: g = inner[i][1]()
        except Exception: continue
        for im, side, crops in B['pilsa_faces'](g):
            if not crops or len(crops) < 6: continue
            R = []
            with torch.no_grad():
                for cr in crops:
                    pr = EA['svm'](torch.from_numpy(EA['prep_s'](cr))[None].to(DEV)).float()[0]
                    lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy(); R.append((EA['greedy'](lp), lp, cr))
            LT = [toks(x[0]) for x in R]; A = [t for l in LT for t in l]
            if len(A) < 40: continue
            s, e, d = locate([vocab.get(x, -1) for x in A], Gi); ref = GT[s:e]
            if d / max(1, len(ref)) > 0.3: continue
            gat = [0] * (len(A) + 1)
            for op in Lv.opcodes(A, ref):
                for k in range(op.src_start, op.src_end): gat[k] = op.dest_start + (k - op.src_start) if op.tag in ('equal', 'replace') else op.dest_start
                if op.tag == 'insert' and op.src_start < len(A): gat[op.src_start] = op.dest_end
            gat[len(A)] = len(ref); st = np.cumsum([0] + [len(l) for l in LT])
            for k in range(1, len(R) - 1):   # 가장자리 행은 빼기
                gold = ''.join(ref[gat[st[k]]:gat[st[k + 1]]])
                if len(LT[k]) < 10 or len(toks(gold)) < 10: continue
                if Lv.distance(LT[k], toks(gold)) / len(toks(gold)) > 0.5: continue   # 정렬이 어긋난 행
                got.append({'greedy': R[k][0], 'lm': GE['beam'](R[k][1], *AB), 'gold': gold, 'img': R[k][2]})
    return got

LV = []
for n in LV_W:
    w = find_work(n)
    if not w: continue
    L = _lines_of(w); random.shuffle(L)
    for x in L[:LV_N]:
        x['work'] = nfc(os.path.basename(w)); x['id'] = len(LV) + 1; LV.append(x)
print('뽑은 행', len(LV), flush=True)
# 그림 저장·보여 주기: 한 장에 8행씩 나란히(오른쪽부터 번호 순서)
from PIL import Image, ImageDraw
H = 900
for s0 in range(0, len(LV), 8):
    grp = LV[s0:s0 + 8]; ims = []
    for x in grp:
        im = x['img'].convert('L'); sc = H / im.size[1]; im = im.resize((max(1, int(im.size[0] * sc)), H)); ims.append(im)
    W = sum(i.size[0] + 40 for i in ims); sheet = Image.new('L', (W, H + 40), 255); dr = ImageDraw.Draw(sheet); x0 = W
    for x, im in zip(grp, ims):
        x0 -= im.size[0] + 40; sheet.paste(im, (x0 + 20, 40)); dr.text((x0 + 20, 8), str(x['id']), fill=0)
    fn = f'{OUTD}/sheet_{s0 // 8 + 1}.png'; sheet.save(fn); display(sheet)
for x in LV: x['img'].convert('L').save(f"{OUTD}/line_{x['id']:02d}.png")
json.dump([{k: v for k, v in x.items() if k != 'img'} for x in LV], open(OUTD + '/lines.json', 'w'), ensure_ascii=False, indent=1)
print('저장', OUTD, flush=True)

def lv_reveal():
    for x in LV: print(x['id'], x['work'][:12], '\n  정답', x['gold'], '\n  우리(보정 없음)', x['greedy'], '\n  우리(사이트 보정)', x['lm'])
