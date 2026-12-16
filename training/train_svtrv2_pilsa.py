# SVTRv2에 AI허브 필사본 전체(약 32만 행)를 더 가르치는 셀(Colab).
#@title ㊱ SVTRv2 + AI허브 필사본 전체: 정답 점검으로 걸러 낸 행을 넣어 이어 학습 (사이트 모델 svtrv2_model_v2에서 출발)
# 1) 10차·SVTRv2와 같은 학습 자료를 부른다(경판, 학습용 보내기, AI허브 목판본, AI허브 필사본 작은 묶음)
# 2) 필사본 전체 묶음(aihub_pilsa_lines_all.zip)을 풀고, 정답 표기를 맞춘다(옛이응 ᅌ → ᄋ: 일부 책만 ᅌ로 적어 둠)
# 3) 지금 SVTRv2로 모든 행을 읽어, 정답과 너무 다른 행(정답 잘못·행 자르기 잘못일 가능성)을 뺀다
# 4) 에폭마다 필사본을 6만 행씩 새로 뽑아 경판 자료와 섞어 배운다
# 5) 시험: 경판 검증, 필사본(유이양문록·명행정의록8), 심청전, 금향졍긔 (언간은 학습·검증 모두 쓰지 않는다)
# 2_학습용_행자료/book_lines.zip(prep_book_lines.py로 만든 원문+정답 작품 행)이 있으면 에폭마다 모두 섞는다.
# 시험용 책은 학습에서 뺀다. 결과는 드라이브 svtrv2_model_p1.pt, result_svtrv2_p1.json
import os, shutil, re, json, random, zipfile, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')   # 메모리 조각남 줄이기(런타임 새로 시작했을 때만 먹힘)
# 셀에서 SV_ADD = True 로 주면 '짧은 추가 학습': 지금 사이트 모델(p1)에서 출발해, 새로 넣은 원문+정답 작품 행(book_lines)을
# 에폭마다 모두 쓰고 기존 자료는 조금만 섞어(잊지 않게) 3에폭만 배운다. 결과는 svtrv2_model_p2.pt (사이트 모델은 안 건드림)
SV_ADD = globals().get('SV_ADD', False)
# 결과 파일 이름은 SV_TAG(기본: 짧은 학습 p2, 처음부터 학습 p3). 사이트 모델 p1 파일은 덮어쓰지 않는다.
SV_TAG = globals().get('SV_TAG', 'p2' if SV_ADD else 'p3'); SV_EP = globals().get('SV_EP', 3 if SV_ADD else 6)
# SV_FROM='p3'처럼 주면 그 모델에서 이어서 배운다(예: SV_FROM='p3'; SV_TAG='p4'; SV_EP=4; SV_LR=5e-5)
SV_INIT = '/content/drive/MyDrive/방각본_판독기/1_모델/svtrv2_model_' + globals().get('SV_FROM', 'p1' if SV_ADD else 'v2') + '.pt'
# 끝 시험표는 지금 사이트 모델과 나란히 놓는다. 사이트 모델이 바뀌면 셀에서 SV_BASE='p4'처럼 준다(기본 p1).
TAG0, TAG1 = globals().get('SV_BASE', 'p1'), SV_TAG
SV_CMP = '/content/drive/MyDrive/방각본_판독기/1_모델/svtrv2_model_' + TAG0 + '.pt'
import requests
RAW = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/'
_src = requests.get(RAW + 'train_svtrv2.py', timeout=60).text
exec(_src[:_src.index('\n# ---------------- 4) 학습')], globals())        # 1)~3): 자료, 모델(v2에서 출발), 전처리

# ---------------- 2) 필사본 전체 묶음 ----------------
PD = '/content/pilsa_lines_all'
if not os.path.exists(PD + '/lines.jsonl'):
    os.makedirs(PD, exist_ok=True); t0 = time.time()
    with zipfile.ZipFile(ROOT + '/3_AI허브_원본/aihub_pilsa/aihub_pilsa_lines_all.zip') as z: z.extractall(PD)
    print('필사본 전체 풀기', int(time.time() - t0), '초', flush=True)
fixt = lambda s: nfc(nfd(s).replace('ᅌ', 'ᄋ')).replace('격자', '')   # '격자': 장서각 전사문의 빈칸 표시(필사자가 문장 사이를 띄워 쓴 자리)가 글자로 남은 것(원문+정답 작품 행)      # 옛이응 → 이응
HOLD = re.compile(r'유이양문록|명행정의록8_|경주최씨댁한글편지')
ALL, drop_ch = [], 0
for l in open(PD + '/lines.jsonl', encoding='utf-8'):
    r = json.loads(l); pth = PD + '/' + r['img']; t = fixt(r['text'])
    if len(G(t)) < 2 or not os.path.exists(pth): continue
    if any(c not in IDX for c in nfd(t)): drop_ch += 1; continue
    if HOLD.search(r['book']): continue
    ALL.append((pth, t, r['book']))
print('필사본 전체 학습 후보', len(ALL), '행 / 글자표 밖 글자로 뺀 행', drop_ch, flush=True)
PS_te = [(p, fixt(t)) for p, t in PS_te]; PSV = random.Random(2).sample(PS_te, min(600, len(PS_te)))

# ---------------- 3) 정답 점검: 지금 모델과 너무 다른 행 빼기 ----------------
FILT = ROOT + '/2_학습용_행자료/pilsa_all_filter_v2.json'
if os.path.exists(FILT):
    keep = set(json.load(open(FILT)))
else:
    # 중간에 끊겨도 이어서 하도록 4천 행쯤마다 드라이브에 적어 둔다
    PART = FILT + '.part'; st = json.load(open(PART)) if os.path.exists(PART) else {'n': len(ALL), 'done': 0, 'keep': []}
    if st['n'] != len(ALL): st = {'n': len(ALL), 'done': 0, 'keep': []}
    todo = list(range(st['done'], len(ALL))); keep = st['keep']
    if st['done']: print('정답 점검 이어서:', st['done'], '행부터', flush=True)
    class _R(torch.utils.data.Dataset):
        def __len__(s): return len(todo)
        def __getitem__(s, j): return prep_s(ALL[todo[j]][0]), todo[j]
    FBS = 64 if torch.cuda.get_device_properties(0).total_memory > 20e9 else 16; gc.collect(); torch.cuda.empty_cache()
    dl = torch.utils.data.DataLoader(_R(), batch_size=FBS, num_workers=4, collate_fn=lambda b: (batch_s([a for a, _ in b]), [i for _, i in b]))
    svm.eval(); t0 = time.time(); bad = collections.Counter(); seen = collections.Counter()
    with torch.no_grad():
        for k, (x, ii) in enumerate(dl):
            with torch.autocast('cuda', dtype=AMP):
                pr = greedy(svm(x.to(DEV)).float())
            for p, i in zip(pr, ii):
                g = graphemes(ALL[i][1]); e = lev(graphemes(p), g) / max(1, len(g)); seen[ALL[i][2]] += 1
                if e <= 0.35: keep.append(i)
                else: bad[ALL[i][2]] += 1
            if (k + 1) % max(1, 4096 // FBS) == 0:
                json.dump({'n': len(ALL), 'done': ii[-1] + 1, 'keep': keep}, open(PART, 'w'))
            if k % 2000 == 0: print(f'  점검 {ii[-1]+1}/{len(ALL)}행 {time.time()-t0:.0f}s', flush=True)
    json.dump(keep, open(FILT, 'w'))
    if os.path.exists(PART): os.remove(PART)
    print('정답 점검으로 뺀 비율이 높은 책:', sorted(((bad[b] / seen[b], seen[b], b) for b in seen if seen[b] >= 50), reverse=True)[:10], flush=True)
# 8_검증용_작품에 들어 있는 작품은 학습에서 뺀다. 폴더 이름이 '12. 작품명_판종_소장처'처럼 번호가 붙어 있어도 번호를 떼고 맨 앞을 작품명으로 읽는다.
# 같은 작품명이라도 필사본과 판본(방각본·활자본)은 텍스트가 전혀 다르므로 갈래가 같을 때만 뺀다(판종미상은 둘 다로 본다).
# (정답 점검 결과 keep은 ALL의 순서에 묶여 있으므로 ALL은 그대로 두고 여기서 거른다)
def _val_works():
    vd = [os.path.join(ROOT, d) for d in os.listdir(ROOT) if nfc(d).startswith('8_')]
    w = set()
    for dp, dn, fn in (os.walk(vd[0]) if vd else []):
        if nfc(os.path.basename(dp)) == '원문': continue
        for d in dn:
            if '_' not in d: continue
            parts = re.sub(r'^\d+\.\s*', '', nfc(d)).split('_')
            name = re.sub(r'\(.*?\)', '', parts[0]).strip(); kind = parts[1] if len(parts) > 1 else ''
            if '필사본' in kind: w.add((name, '필사본'))
            elif '미상' in kind or not kind: w.add((name, '필사본')); w.add((name, '판본'))
            else: w.add((name, '판본'))
    return w
def _book_work(b):
    m = re.match(r'(필사본|목판본)_\d+_[^_]+_(.+?)(?:_\d+)?$', nfc(b))
    if not m: return (nfc(b), '필사본')
    return (re.sub(r'\d+$', '', m.group(2)), '필사본' if m.group(1) == '필사본' else '판본')
# 여러 권짜리 검증 작품은 검증에 쓸 권만 학습에서 뺀다(정답이 작품 전체라도 검증은 몇 권만 하면 충분하다).
# 완월회맹연(장서각 K4-6834, 180책): AI허브 필사본에 179책이 들어 있다. 검증용 목록에는 있지만 받기로 한 권1~10을
# 모두 학습에 쓰기로 했으므로(2026-11-29) 검증용으로 남기는 권 없이 전부 학습에 넣는다.
VAL_VOLS = {'완월회맹연': set()}
def _vol(b):
    m = re.match(r'필사본_\d+_[^_]+_\D+?(\d+)(?:_\d+)?$', nfc(b))
    return int(m.group(1)) if m else None
def _excluded(b):
    w = _book_work(b)
    if w not in VWORKS: return False
    if w[0] in VAL_VOLS: return _vol(b) in VAL_VOLS[w[0]]
    return True
VWORKS = _val_works()
EXV = {i for i in keep if _excluded(ALL[i][2])}
# 언간(한글 편지)은 흘림체라 우리 대상(고소설 필사본·방각본)과 달라 학습에서 뺀다(경주최씨댁한글편지는 위 HOLD로 이미 빠짐).
EONGAN = re.compile(r'편지|언간|간찰|서간|서찰|간독')
EXE = {i for i in keep if EONGAN.search(nfc(ALL[i][2]))}
print('언간이라 학습에서 뺀 행', len(EXE), sorted({ALL[i][2].split('_')[3] if ALL[i][2].count('_') >= 3 else ALL[i][2] for i in EXE})[:20], flush=True)
print('검증용 작품과 같은 작품(같은 갈래)이라 학습에서 뺀 행', len(EXV), sorted({_book_work(ALL[i][2]) for i in EXV}), flush=True)
EXV |= EXE
PALL = [(ALL[i][0], ALL[i][1]) for i in sorted(keep) if i not in EXV]
print('정답 점검 통과', len(PALL), '/', len(ALL), '행', flush=True)
# 원문+정답 작품에서 만든 행(prep_book_lines.py → 2_학습용_행자료/book_lines.zip). 우리 대상 판본과 가장 가까워 에폭마다 모두, 3번씩 넣는다.
# 작품이 많아져 한 작품이 에폭을 다 차지하지 않도록, 에폭마다 작품당 SV_BOOK_CAP행(기본 2500)까지만 새로 뽑는다(작품이 작으면 다 쓴다).
BL = ROOT + '/2_학습용_행자료/book_lines.zip'; BLD = '/content/book_lines'; REP_BOOK = globals().get('SV_REP_BOOK', 3); BK = []; BOOK_CAP = globals().get('SV_BOOK_CAP', 2500)
if os.path.exists(BL):
    if not os.path.exists(BLD + '/lines.jsonl') or os.path.getmtime(BL) > os.path.getmtime(BLD + '/lines.jsonl'):   # 묶음을 새로 만들었으면 다시 푼다
        shutil.rmtree(BLD, ignore_errors=True)
        with zipfile.ZipFile(BL) as z: z.extractall(BLD)
    for l in open(BLD + '/lines.jsonl', encoding='utf-8'):
        r = json.loads(l); t = fixt(r['text'])
        if len(G(t)) < 2 or any(c not in IDX for c in nfd(t)): continue
        BK.append((BLD + '/' + r['img'], t, r.get('book', '')))
    BKB = {}
    for p_, t_, b_ in BK: BKB.setdefault(b_, []).append((p_, t_))
    NBK = sum(min(len(v), BOOK_CAP) for v in BKB.values())
    print('원문+정답 작품 행', len(BK), f'행, {len(BKB)}작품 (에폭마다 작품당 {BOOK_CAP}행까지 {NBK}행, x{REP_BOOK})', flush=True)
else: BKB = {}; NBK = 0
def book_sample():   # 에폭마다 작품당 BOOK_CAP행까지
    return [x for v in BKB.values() for x in (random.sample(v, BOOK_CAP) if len(v) > BOOK_CAP else v)]

def val_s(m):
    return (cer(read_s(m, [p for p, _ in KVA]), [t for _, t in KVA]), cer(read_s(m, [p for p, _ in PSV]), [t for _, t in PSV]))
v0 = val_s(svm); print(f'출발점({os.path.basename(SV_INIT)[13:-3]})  경판 검증 {v0[0]*100:.2f}%  필사본 {v0[1]*100:.2f}%', flush=True)

# ---------------- 4) 학습 (에폭마다 드라이브에 저장, 끊기면 이어서) ----------------
EP = SV_EP; NAH = min(len(AHtr), 25000); NPS = min(len(PALL), 60000); REP_IN = 3; NKP = len(KTR); LR = globals().get('SV_LR', 1.5e-4)
if SV_ADD:   # 새 작품 행이 중심, 기존 자료는 잊지 않을 만큼만. 셀에서 SV_NKP·SV_NPS·SV_NAH·SV_LR·SV_REP_BOOK로 바꿀 수 있다
    assert BK, 'book_lines.zip이 없습니다. prep_book_lines.py를 먼저 돌리세요.'
    NAH = min(len(AHtr), globals().get('SV_NAH', 1500)); NPS = min(len(PALL), globals().get('SV_NPS', 4000))
    NKP = min(len(KTR), globals().get('SV_NKP', 3000)); LR = globals().get('SV_LR', 5e-5); REP_BOOK = globals().get('SV_REP_BOOK', REP_BOOK)
BS = 24 if torch.cuda.get_device_properties(0).total_memory > 20e9 else 12   # T4(16GB)면 12
gc.collect(); torch.cuda.empty_cache(); n_oom = 0
per = NKP + REP_IN * len(INTR) + REP_BOOK * NBK + NAH + NPS; steps = EP * (per // BS)
opt = torch.optim.AdamW(svm.parameters(), lr=LR, weight_decay=0.05)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
ctc = nn.CTCLoss(blank=0, zero_infinity=True)
CKP = ROOT + f'/1_모델/ckpt_svtrv2_{SV_TAG}.pt'; SAVES = ROOT + f'/1_모델/svtrv2_model_{SV_TAG}.pt'; ep0 = 1; best = None; logs = []; MID = 0
CK_EVERY = int(globals().get('SV_CKPT_STEPS', 500))   # 에폭 중간에도 이만큼마다 이어 하기 파일을 남긴다(Colab이 끊겨도 이어서 하도록, 2026-12-16)
if os.path.exists(CKP):
    c0 = torch.load(CKP, map_location=DEV, weights_only=False)
    if c0.get('per') == per and c0.get('chars') == CH:
        svm.load_state_dict(c0['state']); opt.load_state_dict(c0['opt']); sch.load_state_dict(c0['sch'])
        ep0 = c0['ep'] + 1; best = c0['best']; logs = c0['log']
        if c0.get('mid'): ep0 = c0['ep']; MID = c0['mid']   # 에폭 중간에 저장한 것(런타임이 끊겼을 때)
        print('이어서 학습:', ep0, '에폭부터', f"({MID}걸음 뒤부터)" if MID else '', flush=True)
print(f'한 에폭 {per}행(필사본 {NPS}), {per // BS}걸음 x {EP}에폭', flush=True)
for ep in range(ep0, EP + 1):
    tr = random.sample(KTR, NKP) + INTR * REP_IN + book_sample() * REP_BOOK + random.sample(AHtr, NAH) + random.sample(PALL, NPS)
    dl = torch.utils.data.DataLoader(DSS(tr, True), batch_size=BS, shuffle=True, num_workers=4, collate_fn=cols, drop_last=True)
    svm.train(); t0 = time.time(); tot = 0; n = 0
    skip = MID if ep == ep0 else 0; MID = 0   # 끊긴 에폭은 남은 걸음만 한다(자료 순서는 새로 섞임)
    left = len(dl) - skip
    for bi, (x, tg) in enumerate(dl):
        if bi >= left: break
        x = x.to(DEV)
        try:
            with torch.autocast('cuda', dtype=AMP):
                y = svm(x)
            lp = y.float().log_softmax(-1).permute(1, 0, 2)
            tl = torch.tensor([len(t) for t in tg])
            loss = ctc(lp, torch.tensor(sum(tg, [])), torch.full((len(tg),), lp.shape[0], dtype=torch.long), tl)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(svm.parameters(), 5); scaler.step(opt); scaler.update()
        except torch.OutOfMemoryError:   # 아주 긴 행이 몰린 묶음은 건너뛴다
            del x; opt.zero_grad(set_to_none=True); y = lp = loss = None; gc.collect(); torch.cuda.empty_cache(); n_oom += 1
            if n_oom % 10 == 1: print('  메모리 부족으로 건너뛴 묶음', n_oom, flush=True)
            continue
        if sch.last_epoch + 1 < steps: sch.step()
        tot += loss.item(); n += 1
        if n % 1000 == 0: print(f'  {ep}에폭 {n + skip}걸음 loss {tot/n:.3f} {time.time()-t0:.0f}s', flush=True)
        if CK_EVERY and n % CK_EVERY == 0:
            torch.save({'state': svm.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'ep': ep, 'mid': n + skip, 'best': best, 'log': logs, 'chars': CH, 'per': per}, CKP + '.tmp')
            os.replace(CKP + '.tmp', CKP)
    # 저장 기준: 경판 검증 + 필사본 오류율 합
    k, q = val_s(svm); sc = k + q; logs.append((ep, tot / n, k, q))
    if best is None or sc < best:
        print(f'  저장(경판+필사본 {sc*100:.2f}%)', flush=True)
        best = sc; torch.save({'state': svm.state_dict(), 'arch': arch, 'chars': CH, 'H': SH}, SAVES)
    torch.save({'state': svm.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(), 'ep': ep, 'best': best, 'log': logs, 'chars': CH, 'per': per}, CKP)
    print(f'epoch {ep}  loss {tot/n:.3f}  경판 검증 {k*100:.2f}%  필사본 {q*100:.2f}%  {time.time()-t0:.0f}s', flush=True)

# ---------------- 5) 시험: v2(지금 사이트)와 나란히 ----------------
svm.load_state_dict(torch.load(SAVES, map_location=DEV, weights_only=False)['state'])
k, q = val_s(svm)
from rapidfuzz.distance import Levenshtein as Lv
os.environ['BANGAKBON_NO_MAIN'] = '1'
B = {'__name__': 'bulk'}; exec(requests.get(RAW + 'bulk_ocr.py', timeout=60).text, B)
KPG = json.load(gzip.open(ROOT + '/4_말뭉치_비공개/kohico_pages.json.gz', 'rt', encoding='utf-8'))
CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
toks = lambda s: CL.findall(unicodedata.normalize('NFC', s))
GP = [v for kk, v in KPG.items() if kk.startswith('금향정기_2')][0]
GT = [g for g, _ in fix_rep([(t, 0) for kk in sorted(GP) if kk not in ('31ᄀ', '31ᄂ') for t in toks(re.sub(r'\s+', '', GP[kk]))])[0]]
pdf = B['get_commons']('File:CNTS-00109637790 금향졍긔 이종. 권하.pdf', '/content/geumhyang2.pdf'); doc = B['fitz'].open(pdf)
def geum(read_face):
    own_ = []; flat = []
    for i in range(len(doc)):
        no = i + 1
        if not (3 <= no <= 62 or no == 65): continue
        im = B['norm_width'](B['page_gray'](doc, i)); t, bt, cols_ = B['segment'](im)[:3]
        crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols_]
        for s in read_face(crops):
            tk = toks(s); flat += tk; own_ += [no] * len(tk)
    err = collections.Counter(); nn_ = collections.Counter(no >= 36 for no in own_)
    for op in Lv.editops(flat, GT):
        p = min(op.src_pos, len(own_) - 1); err[own_[p] >= 36] += 1
    return err[True] / nn_[True]
sm = random.Random(1).sample(AHte, min(800, len(AHte)))
R = {TAG1: {'경판 검증': k, '필사본': q}}
R[TAG1]['심청전'] = cer(read_s(svm, [p for p, _ in sm]), [t for _, t in sm]); R[TAG1]['금향'] = geum(lambda crops: read_s(svm, crops))
svm.load_state_dict(torch.load(SV_CMP, map_location=DEV, weights_only=False)['state'])
c0 = val_s(svm); R[TAG0] = {'경판 검증': c0[0], '필사본': c0[1]}
R[TAG0]['심청전'] = cer(read_s(svm, [p for p, _ in sm]), [t for _, t in sm]); R[TAG0]['금향'] = geum(lambda crops: read_s(svm, crops))
print(f'\n[언어 모델 없이 글자 오류율]   출발({TAG0})   새로 배움({TAG1})')
for kk in ('경판 검증', '금향', '심청전', '필사본'): print(f'  {kk:8s} {R[TAG0][kk]*100:8.2f}%  {R[TAG1][kk]*100:8.2f}%')
json.dump({'result': R, 'log': logs, 'n_pilsa': len(PALL), 'n_pilsa_all': len(ALL)}, open(ROOT + f'/기록/result_svtrv2_{SV_TAG}.json', 'w'), ensure_ascii=False)
