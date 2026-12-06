# 문맥 보고 한자 병기하기: ByT5-small(구글, Apache 2.0) 인코더를 장서각·세종 말뭉치의 '표기(漢字)'로 추가 학습하는 시험
#
# 하는 일
#   띄어 쓴 옛한글 본문을 바이트 단위로 읽고, 음절마다 '한자 없음(O)' 또는 한자 한 글자를 고른다.
#   고를 수 있는 한자는 학습 자료에서 그 음절에 실제로 붙었던 한자로만 좁힌다(엉뚱한 독음 방지).
#   문맥을 보므로 '도로(道路)'와 순우리말 '도로'(다시)를 앞뒤 말로 가린다.
#
# Colab에서 돌리는 법
#   1. 런타임 유형: GPU(L4나 A100이면 bf16로 빠름. T4는 fp32라 느림)
#   2. 드라이브 연결 뒤  !pip -q install transformers==4.46.3
#   3. !wget -q https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/train_byt5_hanja.py
#      !python train_byt5_hanja.py
#      시간만 재 보려면  !STEPS=200 python train_byt5_hanja.py
#      앞 학습 결과에서 이어 더 배우려면  !INIT=1 STEPS=1000 python train_byt5_hanja.py
#      런타임이 끊기면 같은 명령을 다시 실행하면 저장된 걸음부터 이어 감(1_모델/byt5_hanja/ckpt.pt)
#      옛한글을 먼저 익힌 모델(pretrain_byt5_oldkor.py)에서 시작하고 결과를 따로 두려면
#        !BASE=/content/drive/MyDrive/방각본_판독기/1_모델/byt5_oldkor/model OUT=/content/drive/MyDrive/방각본_판독기/1_모델/byt5_hanja_ok python train_byt5_hanja.py
#
# 사전과 합치기(12월 6일)
#   학습 자료로 '표기→한자' 사전을 만들어(사이트 사전 방식과 같은 규칙) 어절마다 후보를 내고,
#   ByT5는 그 후보 가운데 문맥에 맞는 것을 고르고 달지 말지를 정한다. 시험 면에서 세 가지를 나란히 잰다
#   (ByT5만, 사전만, 사전+ByT5). 문맥을 정말 보는지는 두 가지로 확인한다
#   ① 어절 하나만 넣었을 때와 문장 속에 넣었을 때 점수 비교 ② 시험 면에서 같은 표기가 병기된 곳과 안 된 곳이 섞인 경우,
#   사전은 늘 같은 결정을 하지만 사전+ByT5는 자리마다 다르게 맞히는지
#
# 자료(저장소에 넣지 않음, 드라이브 4_말뭉치_비공개/byt5_hanja/)
#   hanja_train.jsonl.gz, hanja_test.jsonl.gz
#   한 줄 = {"w": 작품, "t": 한자 뺀 본문, "y": [[글자 위치, 한자, 단위 첫 음절이면 1], ...], "ig": [[시작, 끝], ...]}
#   ig = 괄호 한자가 있었지만 독음이 안 맞아 정답으로 못 쓰는 곳(학습·채점에서 뺌)
#   시험(hanja_test)은 유이양문록 권11. 학습에 넣지 않았고, 사전 방식도 같은 면으로 쟀다.
#
# 결과
#   드라이브 1_모델/byt5_hanja/ (인코더 + 머리 + 한자 목록 + 음절별 후보)
#   드라이브 기록/byt5_hanja_<날짜>.json (시험 점수, 사전 방식과 같은 기준)
import os, re, json, gzip, random, time, math, unicodedata, collections, datetime
import torch, torch.nn as nn, torch.nn.functional as F

ROOT = os.environ.get('ROOT', '/content/drive/MyDrive/방각본_판독기')
DATA = ROOT + '/4_말뭉치_비공개/byt5_hanja'
OUT = os.environ.get('OUT', ROOT + '/1_모델/byt5_hanja')
LOG = ROOT + '/기록'
BASE = os.environ.get('BASE', 'google/byt5-small')
MAXB = 500                    # 한 조각 최대 바이트(ByT5는 바이트 하나가 토큰 하나)
BATCH = int(os.environ.get('BATCH', 16))
EPOCHS = float(os.environ.get('EPOCHS', 1))
STEPS = int(os.environ.get('STEPS', 0))      # 0이면 EPOCHS만큼
# 작품마다 병기를 얼마나 촘촘히 했는지가 다르다(정미가례시일기 62%, 윤하정삼문취록 3%).
# 성긴 작품에서 '병기 안 함'을 배우면 모델이 거의 안 달게 된다(12월 4일 첫 시험에서 확인).
# 그래서 '달까 말까'는 촘촘한 작품(음절의 DENSE_MIN 이상에 병기)에서만 배우고,
# 성긴 작품에서는 '병기된 자리에 어떤 한자인가'만 배운다.
DENSE_MIN = float(os.environ.get('DENSE_MIN', 0.15))
DENSE_X = int(os.environ.get('DENSE_X', 4))  # 촘촘한 작품 조각은 여러 번 봄
INIT = os.environ.get('INIT', '')            # 앞 학습 결과(1_모델/byt5_hanja)에서 이어 시작하려면 INIT=1
random.seed(0); torch.manual_seed(0)

# ── 음절 나누기(판독기 화면과 같은 규칙으로 옮길 것) ──
SYL = re.compile('[ᄀ-ᅟꥠ-ꥼ]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*'
                 '|[가-힣][ᆨ-ᇿퟋ-ퟻ]*')
def key(s): return unicodedata.normalize('NFD', s)      # 후보 사전 열쇠: 현대·옛 조합 차이를 없앰

def units(text, y=(), ig=()):
    """본문을 (글자열, 음절인가, 정답한자, 단위첫음절, 무시) 목록으로. 음절은 NFC로 고쳐 씀"""
    lab = {p: (h, f) for p, h, f in y}
    out = []; i = 0
    for m in SYL.finditer(text):
        for c in text[i:m.start()]: out.append((c, False, None, 0, False))
        p = m.start()
        h, f = lab.get(p, (None, 0))
        skip = any(a <= p < b for a, b in ig)
        out.append((unicodedata.normalize('NFC', m.group()), True, h, f, skip))
        i = m.end()
    for c in text[i:]: out.append((c, False, None, 0, False))
    return out

def chunks(us):
    """MAXB 바이트 안에서 되도록 띄어쓰기 자리에서 자른다"""
    cur = []; nb = 0; last_sp = -1
    for u in us:
        b = len(u[0].encode('utf-8'))
        if nb + b > MAXB and cur:
            cut = last_sp + 1 if last_sp > len(cur) // 2 else len(cur)
            yield cur[:cut]; cur = cur[cut:]; nb = sum(len(x[0].encode('utf-8')) for x in cur); last_sp = -1
            for k, x in enumerate(cur):
                if x[0] == ' ': last_sp = k
        cur.append(u); nb += b
        if u[0] == ' ': last_sp = len(cur) - 1
    if cur: yield cur

# ── 사전과 합치기 ──
PUNCT = '“”"‘’\'(《「」』),.!?:;·'
def words_of(meta):
    """조각의 음절 목록을 어절로: [[(조각 안 자리, 음절), ...], ...]. 어절 앞 따옴표 등은 건너뛰고, 음절이 끊기면 그 어절은 거기까지"""
    out = []; cur = []; started = False; broken = False
    for k, m in enumerate(meta):
        c = m[0]
        if c.isspace():
            if cur: out.append(cur)
            cur = []; started = False; broken = False; continue
        is_syl = SYL.fullmatch(c) is not None
        if is_syl and not broken: cur.append((k, c)); started = True
        elif started: broken = True
    if cur: out.append(cur)
    return out

def build_dict(chunks_):
    """학습 조각에서 '표기→한자' 사전(사이트 사전 방식과 비슷한 규칙: 3번 이상·90% 넘게 한 한자면 자동, 나머지는 후보 3개. 합칠 때는 ByT5가 거르므로 한 번 나온 표기도 후보로 넣음)"""
    pairs = collections.defaultdict(collections.Counter); occ = collections.Counter(); tails = collections.Counter()
    for ch in chunks_:
        meta = [(c, h, f, sk) for c, syl, h, f, sk in ch]
        for wd in words_of(meta):
            syls = [c for _, c in wd]
            for L in range(1, min(6, len(syls)) + 1): occ[''.join(syls[:L])] += 1
            i = 0
            while i < len(wd):
                k = wd[i][0]; h, f = meta[k][1], meta[k][2]
                if h and f == 1:
                    j = i + 1
                    while j < len(wd) and meta[wd[j][0]][1] and meta[wd[j][0]][2] == 0: j += 1
                    form = ''.join(c for _, c in wd[i:j]); hj = ''.join(meta[x][1] for x, _ in wd[i:j])
                    pairs[form][hj] += 1
                    if j >= len(wd) or not meta[wd[j][0]][1]: tails[''.join(c for _, c in wd[j:])] += 1
                    i = j
                else: i += 1
    TAIL = {t for t, n in tails.items() if n >= 3} | {''}
    auto, cand = {}, {}
    for f, c in pairs.items():
        tot = sum(c.values()); top, n = c.most_common(1)[0]
        rate = tot / max(occ.get(f, 0), 1)
        if tot >= 3 and n / tot >= 0.9 and rate >= float(os.environ.get("DRATE", 0)): auto[f] = top
        elif tot >= int(os.environ.get("DMIN", 1)): cand[f] = [h for h, _ in c.most_common(3)]
    return auto, cand, TAIL

def dict_spans(meta, D):
    """어절마다 사전이 내는 (음절 자리들, 표기, 'auto'|'cand', [한자 후보...])"""
    auto, cand, TAIL = D; out = []
    for wd in words_of(meta):
        syls = [c for _, c in wd]; got = []; i = 0
        while i < len(syls):
            hit = None
            for L in range(min(6, len(syls) - i), 0, -1):
                f = ''.join(syls[i:i + L])
                if L == 1 and not (i == 0 and len(syls) == 1): continue
                if f in auto: hit = (i, L, f, 'auto', [auto[f]]); break
                if f in cand and L >= 2: hit = (i, L, f, 'cand', cand[f]); break
            if not hit: break
            got.append(hit); i += hit[1]
        while got:
            i, L = got[-1][0], got[-1][1]
            if ''.join(syls[i + L:]) in TAIL: break
            got.pop()
        for i, L, f, kind, hs in got:
            out.append(([wd[x][0] for x in range(i, i + L)], f, kind, [h for h in hs if len(h) == L]))
    return out

def decide_dict(meta, D):
    st = [(c, h, f, sk, 'none', None, []) for c, h, f, sk in meta]
    for ks, form, kind, hs in dict_spans(meta, D):
        if not hs: continue
        for n, k in enumerate(ks):
            c, h, f, sk = meta[k]
            st[k] = (c, h, f, sk, 'auto' if kind == 'auto' else 'cand', hs[0][n] if kind == 'auto' else None, [x[n] for x in hs])
    return st

def decide_comb(meta, rw, D, T, A, AO=None, C=0.3):
    """사전이 낸 자리에서만, ByT5가 달지 말지(T)와 어느 후보인지(A)를 정함. AO가 있으면 사전에 없는 자리도 ByT5가 아주 확실할 때 닮"""
    st = [(c, h, f, sk, 'none', None, []) for c, h, f, sk in meta]
    for ks, form, kind, hs in dict_spans(meta, D):
        if not hs: continue
        pds = [rw[k][1] for k in ks]
        if any(p is None for p in pds): continue
        pann = sum(1 - p[1] for p in pds) / len(pds)
        sc = []
        for x in hs:
            v = 1.0
            for n, p in enumerate(pds): v *= p[2].get(x[n], 1e-6) / max(1 - p[1], 1e-6)
            sc.append(v)
        z = sum(sc); order = sorted(range(len(hs)), key=lambda i: -sc[i]); best = order[0]; conf = sc[best] / z
        for n, k in enumerate(ks):
            c, h, f, sk = meta[k]
            if pann >= T and conf >= A: st[k] = (c, h, f, sk, 'auto', hs[best][n], [hs[i][n] for i in order])
            elif pann >= C: st[k] = (c, h, f, sk, 'cand', None, [hs[i][n] for i in order])
    if AO:
        for k, (c, h, f, sk) in enumerate(meta):
            pd = rw[k][1]
            if st[k][4] != 'none' or pd is None: continue
            lst, pO = pd[0], pd[1]
            if lst and lst[0][0] != 'O' and lst[0][1] >= AO: st[k] = (c, h, f, sk, 'auto', lst[0][0], [lst[0][0]])
    return st

def dict_combine(tr_ch, devi, dres, dev, tres, test, te_raw, predict, score_st):
    t0 = time.time()
    D = build_dict([c for i, (w, c) in enumerate(tr_ch) if i not in devi])
    print(f'\n── 사전과 합치기 ── 사전: 자동 표기 {len(D[0])}개, 후보 표기 {len(D[1])}개, 꼬리 {len(D[2])}종')
    obj = lambda R: R['자동_맞음'] - 3 * (R['자동_틀림'] + R['정답에_없는_자리에_자동병기'])
    best = None
    for T in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        for A in (0.5, 0.7, 0.9):
            for AO in (None, 0.95, 0.98):
                R = score_st([decide_comb(m, rw, D, T, A, AO) for m, rw in dres])[0]
                if best is None or obj(R) > best[0]: best = (obj(R), T, A, AO)
    _, T, A, AO = best
    print(f'개발용으로 고른 문턱: 달기 {T}, 후보 고르기 {A}, 사전 밖 {AO}')
    Rd = score_st([decide_dict(m, D) for m, rw in tres])[0]
    Rc, ex, wrong, miss = score_st([decide_comb(m, rw, D, T, A, AO) for m, rw in tres])
    # ① 어절 하나만 넣었을 때(문맥 없음)
    iso = []
    for cs, _ in test:
        meta = [(c, h, f, sk) for c, syl, h, f, sk in cs]
        for wd in words_of(meta):
            a, b = wd[0][0], wd[-1][0] + 1
            iso.append((cs[a:b], True))
    ires = predict(iso)
    Ri = score_st([decide_comb(m, rw, D, T, A, AO) for m, rw in ires])[0]
    # ② 시험 면에서 같은 표기가 병기된 곳과 안 된 곳이 섞인 경우: 자리마다 '달까 말까'를 맞혔나
    def decisions(res, comb):
        out = []
        for m, rw in res:
            st = decide_comb(m, rw, D, T, A, AO) if comb else decide_dict(m, D)
            for ks, form, kind, hs in dict_spans(m, D):
                if not hs: continue
                gold = m[ks[0]][1] is not None and m[ks[0]][2] == 1
                if any(m[k][3] for k in ks): continue
                out.append((form, gold, st[ks[0]][4] == 'auto'))
        return out
    dd, dc, di = decisions(tres, False), decisions(tres, True), decisions(ires, True)
    both = collections.defaultdict(set)
    for form, g, _ in dd: both[form].add(g)
    mixed = {f for f, v in both.items() if len(v) == 2}
    def acc(ds):
        xs = [(g, a) for f, g, a in ds if f in mixed]
        return {'자리': len(xs), '맞힘': sum(g == a for g, a in xs)}
    amb = {'섞인_표기': len(mixed), '사전': acc(dd), '사전+ByT5': acc(dc), '사전+ByT5_어절만': acc(di),
           '예': sorted(mixed)[:30]}
    DICT = {"정답병기": 2440, "자동_맞음": 1154, "자동_틀림": 97, "후보_안에_정답": 343, "후보_밖": 62,
            "못잡음": 784, "자동병기_전체": 1510, "정답에_없는_자리에_자동병기": 190}
    print('\n유이양문록 권11')
    print(f"{'':24}{'사이트사전':>10}{'사전(다시만듦)':>14}{'사전+ByT5':>10}{'어절만':>8}")
    for kk in DICT: print(f'{kk:24}{DICT[kk]:>10}{Rd.get(kk, 0):>14}{Rc.get(kk, 0):>10}{Ri.get(kk, 0):>8}')
    print('\n같은 표기가 병기된 곳·안 된 곳이 섞인 경우(달까 말까 맞힌 자리):', json.dumps({k: v for k, v in amb.items() if k != '예'}, ensure_ascii=False))
    random.seed(2)
    print('사전+ByT5 헛병기 예:', ', '.join(random.sample(ex, min(30, len(ex)))))
    print('사전+ByT5 자동 틀림 예:', ', '.join(wrong[:20]))
    print(f'({time.time()-t0:.0f}초)')
    return {'문턱': {'달기': T, '후보': A, '사전밖': AO}, '사전_다시만듦': dict(Rd), '사전+ByT5': dict(Rc),
            '사전+ByT5_어절만': dict(Ri), '섞인표기_달까말까': amb}

def load(fn):
    return [json.loads(l) for l in gzip.open(fn, 'rt', encoding='utf-8')]

def main():
    t0 = time.time()
    tr_raw, te_raw = load(DATA + '/hanja_train.jsonl.gz'), load(DATA + '/hanja_test.jsonl.gz')
    # 후보 사전과 한자 목록
    cnt = collections.defaultdict(collections.Counter)
    tr_ch = []
    ns, ny = collections.Counter(), collections.Counter()
    for r in tr_raw:
        ns[r['w']] += len(SYL.findall(r['t'])); ny[r['w']] += len(r['y'])
    DENSE = {w for w in ns if ny[w] / max(ns[w], 1) >= DENSE_MIN}
    print('촘촘한 작품:', ', '.join(f'{w} {ny[w]/ns[w]:.0%}' for w in sorted(DENSE, key=lambda w: -ny[w] / ns[w])))
    for r in tr_raw:
        for ch in chunks(units(r['t'], r['y'], r['ig'])):
            tr_ch.append((r['w'], ch))
            for c, syl, h, f, sk in ch:
                if syl and h: cnt[key(c)][h] += 1
    vocab = ['O'] + sorted({h for c in cnt.values() for h in c})
    vid = {h: i for i, h in enumerate(vocab)}
    cand = {k: [vid[h] for h, _ in c.most_common()] for k, c in cnt.items()}
    print(f'학습 조각 {len(tr_ch)}개, 한자 {len(vocab)-1}자, 한자가 붙은 적 있는 음절 {len(cand)}개')

    # 문턱 고르기용 개발 조각은 촘촘한 작품에서 떼어 둠(시험 면도 촘촘한 쪽)
    random.shuffle(tr_ch)
    dense_ch = [i for i, (w, c) in enumerate(tr_ch) if w in DENSE]
    devi = set(dense_ch[:max(100, len(dense_ch) // 10)])
    dev = [(c, True) for i, (w, c) in enumerate(tr_ch) if i in devi]
    train = []
    for i, (w, c) in enumerate(tr_ch):
        if i in devi: continue
        train += [(c, w in DENSE)] * (DENSE_X if w in DENSE else 1)
    random.shuffle(train)
    test = [list(chunks(units(r['t'], r['y'], r['ig']))) for r in te_raw]
    test = [(c, True) for cs in test for c in cs]

    def encode(item):
        ch, dense = item
        ids = []; pos = []; lab = []; cs = []; meta = []
        for c, syl, h, f, sk in ch:
            if syl:
                cl = cand.get(key(c))
                if cl:                       # 한자가 붙은 적 있는 음절만 고르게 한다
                    pos.append(len(ids)); cs.append([0] + cl)
                    lab.append(-100 if sk else ((0 if dense else -100) if not h else (1 + cl.index(vid[h]) if h in vid and vid[h] in cl else -100)))
                    meta.append((c, h, f, sk))
                else:
                    meta.append((c, h, f, sk)); pos.append(None); cs.append(None); lab.append(None)
            else:
                meta.append((c, None, 0, False)); pos.append(None); cs.append(None); lab.append(None)
            ids += [b + 3 for b in c.encode('utf-8')]
        ids.append(1)                        # </s>
        return ids, pos, cs, lab, meta, dense

    from transformers import T5EncoderModel
    dev_t = 'cuda' if torch.cuda.is_available() else 'cpu'
    # bf16은 L4·A100(계산 능력 8 이상)에서만. T4는 bf16을 흉내만 내서 느리고, fp16은 T5가 넘침(NaN) → fp32
    bf16 = dev_t == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    init = INIT and os.path.exists(OUT + '/encoder/config.json')
    enc = T5EncoderModel.from_pretrained(OUT + '/encoder' if init else BASE).to(dev_t)
    enc.gradient_checkpointing_enable()          # 메모리 절약(T4 15GB에서 터지지 않게), 대신 조금 느려짐
    H = enc.config.d_model
    head = nn.Linear(H, len(vocab)).to(dev_t)
    if init:
        head.load_state_dict(torch.load(OUT + '/head.pt', map_location=dev_t)); print('앞 학습 결과에서 시작')

    def forward(batch):
        enc_b = [encode(c) for c in batch]
        L = max(len(e[0]) for e in enc_b)
        ids = torch.zeros(len(batch), L, dtype=torch.long)
        att = torch.zeros(len(batch), L, dtype=torch.long)
        for i, e in enumerate(enc_b):
            ids[i, :len(e[0])] = torch.tensor(e[0]); att[i, :len(e[0])] = 1
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            hs = enc(input_ids=ids.to(dev_t), attention_mask=att.to(dev_t)).last_hidden_state
        bi, ti, cl, lb, back, noO = [], [], [], [], [], []
        for i, (_, pos, cs, lab, meta, dense) in enumerate(enc_b):
            for k, p in enumerate(pos):
                if p is None: continue
                bi.append(i); ti.append(p); cl.append(cs[k]); lb.append(lab[k]); back.append((i, k)); noO.append(not dense)
        if not bi: return None, None, None, enc_b, back
        x = hs[torch.tensor(bi, device=dev_t), torch.tensor(ti, device=dev_t)].float()
        logit = head(x)                                         # [N, V]
        W = max(len(c) for c in cl)
        idx = torch.zeros(len(cl), W, dtype=torch.long); msk = torch.zeros(len(cl), W, dtype=torch.bool)
        for j, c in enumerate(cl): idx[j, :len(c)] = torch.tensor(c); msk[j, :len(c)] = True
        idx, msk = idx.to(dev_t), msk.to(dev_t)
        sub = logit.gather(1, idx).masked_fill(~msk, -1e9)      # 후보 안에서만 고름
        if any(noO):                                            # 성긴 작품: '병기 없음'은 빼고 어떤 한자인지만
            sub[torch.tensor(noO, device=dev_t), 0] = -1e9
        return sub, torch.tensor(lb, device=dev_t), idx, enc_b, back

    # 한 걸음 = BATCH조각. GPU에는 MICRO조각씩 나눠 올리고 기울기를 모은다(메모리 절약)
    MICRO = int(os.environ.get('MICRO', BATCH if bf16 else 4))
    steps = STEPS or int(math.ceil(len(train) / BATCH * EPOCHS))
    opt = torch.optim.AdamW([{'params': enc.parameters(), 'lr': 1e-4}, {'params': head.parameters(), 'lr': 1e-3}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * max(0.05, 1 - s / steps))
    # 런타임이 끊겨도 이어 가도록 500걸음마다 드라이브에 저장
    os.makedirs(OUT, exist_ok=True); CK = OUT + '/ckpt.pt'; k = 0
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=dev_t)
        if ck.get('steps') == steps and ck.get('vocab') == len(vocab) and ck.get('ver') == 2:
            enc.load_state_dict(ck['enc']); head.load_state_dict(ck['head'])
            opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch']); k = ck['k']
            print(f'이어서 학습: {k}걸음부터')
        del ck
    print(f'학습 {len(train)}조각, {steps}걸음(한 걸음 {BATCH}조각, {MICRO}조각씩), 장치 {dev_t}, bf16={bf16}')
    enc.train(); ema = None; t1 = time.time(); k0 = k
    order = [i for _ in range(int(math.ceil(steps * BATCH / len(train))) + 1) for i in range(0, len(train), BATCH)]
    while k < steps:
        i = order[k]; batch = train[i:i + BATCH]
        opt.zero_grad(); tot = 0.0; n = 0
        for m in range(0, len(batch), MICRO):
            sub, lb, _, _, _ = forward(batch[m:m + MICRO])
            if sub is None or (lb != -100).sum() == 0: continue
            loss = F.cross_entropy(sub, lb, ignore_index=-100)
            (loss * len(batch[m:m + MICRO]) / len(batch)).backward(); tot += loss.item(); n += 1
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 1.0)
        opt.step(); sch.step(); k += 1
        if n: ema = tot / n if ema is None else 0.98 * ema + 0.02 * tot / n
        if k % 50 == 0:
            el = time.time() - t1
            print(f'{k}/{steps} 손실 {ema:.4f}  {el/60:.1f}분 (남은 {el/(k-k0)*(steps-k)/60:.0f}분쯤)', flush=True)
        if k % 500 == 0 or k == steps:
            torch.save({'enc': enc.state_dict(), 'head': head.state_dict(), 'opt': opt.state_dict(),
                        'sch': sch.state_dict(), 'k': k, 'steps': steps, 'vocab': len(vocab), 'ver': 2}, CK + '.tmp')
            os.replace(CK + '.tmp', CK)

    # ── 예측: 음절마다 (확률 내림차순 [(한자, p)], p(O)) ──
    enc.eval()
    @torch.no_grad()
    def predict(chs):
        res = []
        for i in range(0, len(chs), 32):
            sub, _, idx, enc_b, back = forward(chs[i:i + 32])
            rows = [[(m[0], None) for m in e[4]] for e in enc_b]
            if sub is not None:
                pr = sub.softmax(-1); top = pr.topk(min(4, pr.shape[1]), -1)
                for j, (bi, kk) in enumerate(back):
                    lst = [(vocab[idx[j, t].item()], top.values[j, n].item()) for n, t in enumerate(top.indices[j].tolist())]
                    pO = pr[j, 0].item()
                    full = {vocab[idx[j, t].item()]: pr[j, t].item() for t in range(idx.shape[1]) if pr[j, t].item() > 1e-6}
                    rows[bi][kk] = (rows[bi][kk][0], (lst, pO, full))
            for e, rw in zip(enc_b, rows): res.append((e[4], rw))
        return res

    def score(res, A=0.9, C=0.3):
        """사전 방식(annot.py)과 같은 기준으로 셈: 정답 병기 단위마다 자동 맞음/틀림, 후보 안/밖, 못잡음"""
        sts = []
        for meta, rw in res:
            st = []
            for (c, h, f, sk), (_, pd) in zip(meta, rw):
                if pd is None: st.append((c, h, f, sk, 'none', None, [])); continue
                lst, pO = pd[0], pd[1]
                nz = [(x, p) for x, p in lst if x != 'O']
                if nz and lst[0][0] != 'O' and lst[0][1] >= A: st.append((c, h, f, sk, 'auto', lst[0][0], [x for x, _ in nz[:3]]))
                elif nz and 1 - pO >= C: st.append((c, h, f, sk, 'cand', None, [x for x, _ in nz[:3]]))
                else: st.append((c, h, f, sk, 'none', None, []))
            sts.append(st)
        return score_st(sts)

    def score_st(sts):
        """음절마다 (글자, 정답한자, 단위첫음절, 무시, 'auto'|'cand'|'none', 고른 한자, 후보들) 목록으로 채점"""
        R = collections.Counter(); ex_auto = []; wrong = []; miss = collections.Counter()
        for st in sts:
            # 정답 단위
            i = 0
            while i < len(st):
                if st[i][1] and st[i][2] == 1 and not st[i][3]:
                    j = i + 1
                    while j < len(st) and st[j][1] and st[j][2] == 0: j += 1
                    u = st[i:j]; R['정답병기'] += 1
                    form = ''.join(x[0] for x in u); gold = ''.join(x[1] for x in u)
                    if all(x[4] == 'auto' for x in u):
                        if all(x[5] == x[1] for x in u): R['자동_맞음'] += 1
                        else: R['자동_틀림'] += 1; wrong.append(f"{form}({gold}→{''.join(x[5] for x in u)})")
                    elif all(x[4] in ('auto', 'cand') for x in u):
                        if all(x[1] in x[6] for x in u): R['후보_안에_정답'] += 1
                        else: R['후보_밖'] += 1
                    else: R['못잡음'] += 1; miss[f'{form}({gold})'] += 1
                    i = j
                else: i += 1
            # 자동 병기 덩이(한 어절 안 이어진 자동 음절) 수와, 정답이 없는 자리에 단 것
            i = 0
            while i < len(st):
                if st[i][4] == 'auto':
                    j = i + 1
                    while j < len(st) and st[j][4] == 'auto' and st[j - 1][0] != ' ': j += 1
                    u = st[i:j]; R['자동병기_전체'] += 1
                    if not any(x[1] or x[3] for x in u):
                        R['정답에_없는_자리에_자동병기'] += 1; ex_auto.append(''.join(x[0] for x in u) + '(' + ''.join(x[5] for x in u) + ')')
                    i = j
                else: i += 1
        return R, ex_auto, wrong, miss

    dres = predict(dev)
    print('개발용으로 자동 문턱 고르기(자동 맞음 − 3×(자동 틀림+헛병기)이 가장 큰 값)')
    best = None
    for A in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
        R, *_ = score(dres, A)
        v = R['자동_맞음'] - 3 * (R['자동_틀림'] + R['정답에_없는_자리에_자동병기'])
        print(' ', A, dict(R))
        if best is None or v > best[0]: best = (v, A)
    A = best[1]
    tres = predict(test)
    sweep = {str(a): dict(score(tres, a)[0]) for a in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)}
    R, ex_auto, wrong, miss = score(tres, A)
    DICT = {"정답병기": 2440, "자동_맞음": 1154, "자동_틀림": 97, "후보_안에_정답": 343, "후보_밖": 62,
            "못잡음": 784, "자동병기_전체": 1510, "정답에_없는_자리에_자동병기": 190}   # 사이트 사전 방식, 같은 면
    print('\n유이양문록 권11, 자동 문턱', A)
    print(f"{'':24}{'ByT5':>8}{'사전':>8}")
    for kk in DICT: print(f'{kk:24}{R.get(kk, 0):>8}{DICT[kk]:>8}')
    random.seed(1)
    print('헛병기 예:', ', '.join(random.sample(ex_auto, min(40, len(ex_auto)))))
    print('자동 틀림 예:', ', '.join(wrong[:30]))
    print('못잡음 많은 것:', miss.most_common(30))

    os.makedirs(OUT, exist_ok=True); os.makedirs(LOG, exist_ok=True)
    enc.save_pretrained(OUT + '/encoder')
    torch.save(head.state_dict(), OUT + '/head.pt')
    json.dump({'vocab': vocab, 'cand': cand, 'auto': A, 'cand_min': 0.3, 'maxb': MAXB, 'base': BASE},
              open(OUT + '/meta.json', 'w'), ensure_ascii=False)
    comb = dict_combine(tr_ch, devi, dres, dev, tres, test, te_raw, predict, score_st)
    day = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    json.dump({'날짜': day, '모델': BASE, '걸음': steps, '학습조각': len(train), '자동문턱': A,
               '시험_유이양문록11': dict(R), '문턱별': sweep, '사전방식': DICT, '사전결합': comb, '걸린분': round((time.time() - t0) / 60, 1)},
              open(f'{LOG}/byt5_hanja_{day}.json', 'w'), ensure_ascii=False, indent=1)
    print('저장:', OUT, f'{LOG}/byt5_hanja_{day}.json')

if __name__ == '__main__':
    main()
