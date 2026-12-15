# 앞 면에서 고친 글로 판독 모델의 마지막 층만 이 책에 맞춰 조정하면 뒤 면이 나아지는지 재기(Colab, 사이트에는 넣지 않음).
# 쓰는 법(셀): AD_A='p7'; exec(requests.get(RAW + 'training/probes/adapt_head_probe.py').text)
# 흉내 내는 상황: 이용자가 한 면씩 읽으며 앞의 1면(또는 3면)을 정답대로 고친 뒤 뒤 면을 읽는다.
#   1) 검증 작품마다 맨 앞 면들(표지 다음부터)을 '고친 면'으로 쓴다. 정답 텍스트에서 그 면 구간을 찾아 행마다 나눠 준다.
#   2) 판독 모델에서 자모를 고르는 마지막 층(Linear) 바로 앞의 특징을 뽑아 두고, 고친 면의 행으로 그 층만 CTC로 조금 학습한다.
#      원래 값에서 멀어지지 않게 묶는다(AD_REG). 모델의 나머지는 그대로다(브라우저에서도 몇 초면 되는 크기).
#   3) 뒤쪽에서 고르게 뽑은 면(AD_TEST개)을 읽어 다음을 견준다(보정은 채점용 언어 모델, 세기는 사이트와 같이 묶음별).
#        기본      : 지금 모델 + 보정
#        책 LM     : 지금 사이트 방식(고친 글로 만든 빈도표를 보정에 섞기, KP.cacheLM과 같은 계산)
#        층 조정   : 마지막 층 조정 + 보정
#        층+책 LM  : 둘 다
#      보정 없는(greedy) 오류율도 함께 찍는다.
#   4) 묶음별·작품별로 찍고 '기록/층조정시험_<시각>.json'에 남긴다. 정답 문장은 남기지 않는다.
# AD_K(기본 [1, 3]): 고친 면 수. AD_SET: (학습률, 묶는 세기) 후보들. 후보는 보정 없는 판독으로만 모두 견주고,
#   보정 판독은 미리 정한 AD_SET_LM 하나로만 한다(뒤 면 점수를 보고 고르면 점수가 부풀기 때문).
# AD_GROUPS: 묶음 고르기(기본 필사본, 완판, 경판 순서)
import math, datetime, requests
EV_A = globals().get('AD_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
AD_K = globals().get('AD_K', [1, 3]); AD_SET = globals().get('AD_SET', [(3e-4, 0.01), (1e-3, 0.01), (1e-3, 0.1), (3e-3, 0.01)])
AD_SET_LM = globals().get('AD_SET_LM', (1e-3, 0.01)); AD_STEPS = globals().get('AD_STEPS', 60); AD_TEST = globals().get('AD_TEST', 6)
AD_GROUPS = globals().get('AD_GROUPS', ['필사본', '완판', '경판'])
WORKS_ALL = {'경판': [5, 6, 7, 9, 11, 13, 32, 39, 44, 30, 12, 33, 43, 37, 40, 18, 8], '완판': [15, 35, 36, 25], '필사본': [110, 117, 149, 150, 96, 23]}
WORKS_ALL = {**WORKS_ALL, **globals().get('AD_WORKS', {})}   # AD_WORKS={'필사본': [20, 27, 28]}처럼 작품을 골라 볼 수 있다
GE = EA['G']; CH = list(GE['CH']); IDX = {c: i + 1 for i, c in enumerate(CH)}; NC = len(CH) + 1
svm = EA['svm']; nnF = torch.nn.functional

# ---- 마지막 층 찾기: 출력이 (자모 수 + 빈칸)인 마지막 Linear ----
fc = [m for m in svm.modules() if isinstance(m, torch.nn.Linear) and m.out_features == NC][-1]
_feat = {}
fc.register_forward_hook(lambda m, i, o: _feat.__setitem__('x', i[0].detach()))
W0, b0 = fc.weight.detach().float().clone(), fc.bias.detach().float().clone()
W0d, b0d = W0.to(DEV), b0.to(DEV)
print('마지막 층', tuple(W0.shape), flush=True)

def read_lines(crops):
    """행 그림들 → [(greedy 판독, 확신도, log 확률(np), 특징(torch, CPU fp16))]"""
    out = []
    with torch.no_grad():
        for cr in crops:
            pr = svm(torch.from_numpy(EA['prep_s'](cr))[None].to(DEV)).float()[0]
            f = _feat['x'].float()[0]
            if not out:   # 처음 한 번: 출력이 softmax(마지막 층(특징))과 같은지 확인
                chk = (f @ W0d.T + b0d).softmax(-1)
                assert torch.allclose(chk, pr, atol=1e-3), '마지막 층 뒤에 다른 계산이 있습니다'
            lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy(); k = lp.argmax(-1); m = lp.max(-1)
            out.append((EA['greedy'](lp), float(np.exp(m[k > 0]).mean()) if (k > 0).any() else 0.0, lp, f.half().cpu()))
    return out

def faces_of(opener, pilsa):
    try: g = opener()
    except Exception as ex: print('  못 읽은 면', ex, flush=True); return []
    if pilsa: fs = B['pilsa_faces'](g)
    else: fs = [(B['norm_width'](im), side, None) for im, side, _ in B['split_spread'](g)]
    res = []
    for im, side, crops in fs:
        if crops is None:
            try: t, bt, cols = B['segment'](im)[:3]
            except Exception: continue
            crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
        if len(crops) < 6: continue
        R = read_lines(crops); txt = [x[0] for x in R]; conf = [x[1] for x in R]; nn_, rm = len(R), set()
        for k in range(min(2, nn_)):
            if not junk(txt[k], conf[k]): break
            rm.add(k)
        for k in range(nn_ - 1, max(nn_ - 3, -1), -1):
            if k in rm or not junk(txt[k], conf[k]): break
            rm.add(k)
        keep = [R[k] for k in range(nn_) if k not in rm]
        lens = [len(B['G'](x[0])) for x in keep]
        if not keep or all(x < 3 for x in lens[:6]) or float(np.median(lens)) < 8 or np.mean(conf) < 0.55: continue
        res.append((side, keep))
    return res

def place(lines, GT, Gi, vocab):
    """면 판독을 정답 어디에 해당하는지 찾고, 행마다 정답 글자를 나눠 준다. (구간 글자들, 행별 정답 토큰들) 또는 None"""
    LT = [toks(x[0]) for x in lines]; A = [t for l in LT for t in l]
    if len(A) < 20: return None
    s, e, d = locate([vocab.get(x, -1) for x in A], Gi)
    ref = GT[s:e]
    if d / max(1, len(ref)) > 0.4: return None
    gat = [0] * (len(A) + 1)
    for op in Lv.opcodes(A, ref):
        tag, i1, i2, j1, j2 = op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end
        for i in range(i1, i2): gat[i] = j1 + (i - i1) if tag in ('equal', 'replace') else j1
        if tag == 'insert' and i1 < len(A): gat[i1] = j2
    gat[len(A)] = len(ref)
    starts = np.cumsum([0] + [len(l) for l in LT])
    per = [ref[gat[starts[k]]:gat[starts[k + 1]]] if len(LT[k]) else [] for k in range(len(LT))]
    return ref, per

# ---- 책 언어 모델(KP.cacheLM과 같은 계산) ----
BASE_LMP = GE['lmp']
def cache_lmp(lines, lamMax=0.25, half=1500):
    N = GE['N']; V = len(CH); ok = set(CH); ctx = {}; n = 0
    for line in lines:
        seq = '^' * (N - 1)
        for c in unicodedata.normalize('NFD', line):
            if c not in ok: seq = ''; continue
            seq += c; i = len(seq) - 1; n += 1
            for h in range(0, min(N - 1, i) + 1):
                e = ctx.setdefault(seq[i - h:i], [0, 0, {}])
                if c not in e[2]: e[1] += 1
                e[2][c] = e[2].get(c, 0) + 1; e[0] += 1
    if not n: return BASE_LMP
    lam = lamMax * n / (n + half); memo = {}
    def pc(h, c):
        e = ctx.get(h)
        if h == '': return ((e[2].get(c, 0) + e[1] / V) / (e[0] + e[1])) if e else 1 / V
        lo = pc(h[1:], c); return lo if not e else (e[2].get(c, 0) + e[1] * lo) / (e[0] + e[1])
    def lmp(h, c):
        k = (h, c); v = memo.get(k)
        if v is None:
            v = (1 - lam) * BASE_LMP(h, c) + lam * pc(h, c)
            if len(memo) > 500000: memo.clear()
            memo[k] = v
        return v
    return lmp

def beam_with(lp, lmp, ab):
    GE['lmp'] = lmp
    try: return GE['beam'](lp, *ab)
    finally: GE['lmp'] = BASE_LMP

# ---- 마지막 층 조정 ----
ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
def adapt(train, lr, reg):
    """train: [(특징, 정답 자모 번호들)] → 조정한 (W, b)"""
    W = W0.clone().to(DEV).requires_grad_(); b = b0.clone().to(DEV).requires_grad_(); w0 = W0.to(DEV); bb0 = b0.to(DEV)
    opt = torch.optim.Adam([W, b], lr=lr)
    fs = [f.float().to(DEV) for f, _ in train]; tg = [torch.tensor(t, dtype=torch.long, device=DEV) for _, t in train]
    for _ in range(AD_STEPS):
        loss = 0
        for f, t in zip(fs, tg):
            lp = (f @ W.T + b).log_softmax(-1)[:, None, :]
            loss = loss + ctc(lp, t[None], torch.tensor([lp.shape[0]]), torch.tensor([len(t)]))
        loss = loss / len(fs) + reg * (((W - w0) ** 2).sum() + ((b - bb0) ** 2).sum())
        opt.zero_grad(); loss.backward(); opt.step()
    return W.detach(), b.detach()
def relp(f, Wb):
    W, b = Wb
    with torch.no_grad(): return (f.float().to(DEV) @ W.T + b).log_softmax(-1).cpu().numpy()

def work_probe(n, grp):
    work = find_work(n)
    if not work: print(f'[{n}] 폴더를 못 찾음', flush=True); return None
    name = nfc(os.path.basename(work)); pilsa = grp == '필사본'; ab = SITE_AB[grp]; t0 = time.time()
    GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
    # 고친 면: 앞에서부터 정답에 놓이는 면을 max(AD_K)개
    ada, i = [], 0
    while len(ada) < max(AD_K) and i < min(len(inner), 12):
        for side, lines in faces_of(inner[i][1], pilsa):
            pl = place(lines, GT, Gi, vocab)
            if pl and len(ada) < max(AD_K): ada.append((lines, pl[1]))
        i += 1
    rest = inner[i:]
    if not ada or len(rest) < 2: print(f'[{grp}] {name}: 고친 면이나 뒤 면이 모자람', flush=True); return None
    pick = sorted({round(j * (len(rest) - 1) / max(1, AD_TEST - 1)) for j in range(AD_TEST)}) if len(rest) > AD_TEST else range(len(rest))
    test = []
    for j in pick:
        for side, lines in faces_of(rest[j][1], pilsa):
            pl = place(lines, GT, Gi, vocab)
            if pl: test.append((lines, pl[0]))
    if not test: print(f'[{grp}] {name}: 뒤 면을 정답에 못 놓음', flush=True); return None
    nref = sum(len(r) for _, r in test)
    def cer(outs):   # outs: 면마다 행 판독들
        return round(100 * sum(Lv.distance([t for s in o for t in toks(s)], r) for o, (_, r) in zip(outs, test)) / max(1, nref), 2)
    res = {'번호': n, '작품': name, '묶음': grp, '고친 면': len(ada), '뒤 면': len(test), '정답 글자': nref}
    res['기본 greedy'] = cer([[x[0] for x in L] for L, _ in test])
    res['기본'] = cer([[GE['beam'](x[2], *ab) for x in L] for L, _ in test])
    for k in AD_K:
        if k > len(ada): continue
        src = ada[:k]; train = []; gold_lines = []
        for lines, per in src:
            for x, g in zip(lines, per):
                if len(g) < 2: continue
                tt = [IDX.get(c) for c in unicodedata.normalize('NFD', ''.join(g))]
                if None in tt: continue
                if Lv.distance(toks(x[0]), g) / len(g) > 0.5: continue   # 정렬이 어긋난 행은 빼기
                train.append((x[3], tt)); gold_lines.append(''.join(g))
        res[f'k{k} 학습 행'] = len(train)
        if not train: continue
        lm = cache_lmp(gold_lines)
        res[f'k{k} 책 LM'] = cer([[beam_with(x[2], lm, ab) for x in L] for L, _ in test])
        Wb = None
        for lr, reg in AD_SET:
            W_ = adapt(train, lr, reg)
            res[f'k{k} 층 greedy lr{lr} reg{reg}'] = cer([[GE['greedy'](relp(x[3], W_)) for x in L] for L, _ in test])
            if (lr, reg) == tuple(AD_SET_LM): Wb = W_
        if Wb is None: Wb = adapt(train, *AD_SET_LM)
        lps = [[relp(x[3], Wb) for x in L] for L, _ in test]
        res[f'k{k} 층 조정'] = cer([[GE['beam'](lp, *ab) for lp in L] for L in lps])
        res[f'k{k} 층+책 LM'] = cer([[beam_with(lp, lm, ab) for lp in L] for L in lps])
    res['걸린 초'] = round(time.time() - t0)
    print(f'[{grp}] {name}: ' + '  '.join(f'{k} {v}' for k, v in res.items() if k not in ('번호', '작품', '묶음')), flush=True)
    return res

if True:
    R = []; fn = ROOT + f"/기록/층조정시험_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
    for grp in AD_GROUPS:
        for n in WORKS_ALL[grp]:
            try:
                r = work_probe(n, grp)
                if r: R.append(r); json.dump(R, open(fn, 'w'), ensure_ascii=False, indent=1)
            except Exception as ex:
                import traceback; traceback.print_exc(); print(f'[{n}] 실패: {ex}', flush=True)
    print('\n[묶음별 글자 오류율] 글자 가중 / 기본보다 나은 작품 수·못한 작품 수')
    for grp in AD_GROUPS:
        rs = [r for r in R if r['묶음'] == grp and r['기본'] < 15]
        if not rs: continue
        tot = sum(r['정답 글자'] for r in rs); print(f'  {grp} ({len(rs)}작품, {tot}자)')
        cols = ['기본 greedy'] + [f'k{k} 층 greedy lr{lr} reg{reg}' for k in AD_K for lr, reg in AD_SET] + ['기본'] + [f'k{k} {c}' for k in AD_K for c in ('책 LM', '층 조정', '층+책 LM')]
        for c in cols:
            rr = [r for r in rs if c in r]
            if not rr: continue
            t2 = sum(r['정답 글자'] for r in rr); v = sum(r[c] * r['정답 글자'] for r in rr) / t2
            ref = None if c == '기본 greedy' else ('기본 greedy' if 'greedy' in c else '기본')
            wl = f"   나음 {sum(r[c] < r[ref] for r in rr)} / 못함 {sum(r[c] > r[ref] for r in rr)}" if ref and c != '기본' else ''
            print(f'    {c:14s} {v:6.2f}%' + wl)
    print('저장', fn)
