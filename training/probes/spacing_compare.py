# 띄어쓰기 모델 비교 시험(Colab, GPU). 같은 시험 자료로 다음을 나란히 잰다.
#   site      : 지금 사이트 모델(web/spacer.wasm, 글자 합성곱)
#   v2        : PyKoSpacing v2(gogamza/kotag-0.8b, Qwen3.5-0.8B 기반 태그 모델)를 그대로
#   v2_mod    : 같은 모델에 옛한글 음절을 가장 가까운 현대 음절로 바꿔 넣기(ᄒᆞ→하, ᄃᆡ→대 …)
#   v1ft      : PyKoSpacing v1을 우리 학습 자료(현대 음절로 바꿔)로 이어 학습
#   byt5      : 옛한글을 익힌 ByT5(1_모델/byt5_oldkor/model)의 인코더에 '뒤 띄움' 판정 층을 얹어 학습
# 시험 자료: 장서각 뉴시삼대록 권5(sp_test4), KOHICO 금향졍긔(sp_test_kohico4).
#   판독 오류 흉내: 글자 묶음의 5%·10%를 같은 시험 자료의 다른 글자로 바꾼 판도 함께 잰다(SPC_NOISE).
# 자료: 4_말뭉치_비공개/띄어쓰기/ (sp_train4_*of6, sp_test4, sp_test_kohico4). 저장소에 넣지 않는다.
# 주의: ByT5 사전학습 말뭉치에는 장서각 뉴시삼대록이 들어 있을 수 있다(검증 작품·시험용만 뺐음).
#   그래서 byt5의 뉴시삼대록 값은 부풀 수 있고, 금향졍긔(검증 작품이라 말뭉치에서 뺌) 값을 기준으로 본다.
# PyKoSpacing은 GPL-3.0이다. 이 시험은 재기만 하고, 판독기에 넣으려면 사용 조건을 먼저 따져야 한다.
#
# 쓰는 법(Colab, GPU A100 또는 L4. T4면 float32로 돌아 ByT5 학습이 1시간 넘게 걸릴 수 있음)
#   !pip -q install "pykospacing[v2] @ git+https://github.com/haven-jeon/PyKoSpacing.git" onnxruntime
#   from google.colab import drive; drive.mount('/content/drive')
#   import requests; SPC_RUN = ['site', 'v2', 'v2_mod', 'byt5']        # v1ft는 TensorFlow가 있어야 함
#   exec(requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/probes/spacing_compare.py').text)
# 결과: 기록/띄어쓰기_비교_<날짜시각>.json
import os, re, gzip, json, time, random, difflib, unicodedata, glob, io
import numpy as np, requests

ROOT = globals().get('ROOT', '/content/drive/MyDrive/방각본_판독기')
SPD = ROOT + '/4_말뭉치_비공개/띄어쓰기/'
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
SPC_RUN = globals().get('SPC_RUN', ['site', 'v2', 'v2_mod', 'byt5'])
SPC_NOISE = globals().get('SPC_NOISE', [0, 0.05, 0.10])
BYT5_BASE = globals().get('BYT5_BASE', ROOT + '/1_모델/byt5_oldkor/model')
BYT5_STEPS = globals().get('BYT5_STEPS', 4000)
V1_STEPS = globals().get('V1_STEPS', 6000)

CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
PUNCT = re.compile(r'[.,?!:;·…\-]')
def prep(line):
    """한 줄 → (글자 묶음 목록, 뒤 띄움 0/1). 문장부호는 판독문에 없으니 뺀다(train_spacer.py와 같음)."""
    line = PUNCT.sub(' ', unicodedata.normalize('NFC', line)); line = re.sub(r' +', ' ', line).strip()
    toks, lab = [], []
    for g in CL.findall(line):
        if g == ' ':
            if lab: lab[-1] = 1
        else: toks.append(g); lab.append(0)
    if lab: lab[-1] = 1
    return toks, lab

# ---- 옛한글 음절을 가장 가까운 현대 음절로(글자 수는 그대로) ----
MOD_L = {chr(c) for c in range(0x1100, 0x1113)}; MOD_V = {chr(c) for c in range(0x1161, 0x1176)}; MOD_T = {chr(c) for c in range(0x11A8, 0x11C3)}
V_MAP = {'ᆞ': 'ᅡ', 'ᆡ': 'ᅢ', 'ᆈ': 'ᅲ', 'ᆔ': 'ᅲ'}
TENSE = {'KIYEOK': 'SSANGKIYEOK', 'TIKEUT': 'SSANGTIKEUT', 'PIEUP': 'SSANGPIEUP', 'SIOS': 'SSANGSIOS', 'CIEUC': 'SSANGCIEUC'}
def _near(ch, modset, kind):
    if ch in modset: return ch
    if kind == 'V' and ch in V_MAP: return V_MAP[ch]
    try: n = unicodedata.name(ch)
    except ValueError: n = ''
    parts = n.split(' ')[-1].split('-') if n else []
    cands = ([TENSE.get(parts[-1], parts[-1])] if kind == 'L' and len(parts) >= 2 and parts[0] in ('SIOS', 'PIEUP') else []) + parts
    pre = {'L': 'HANGUL CHOSEONG ', 'V': 'HANGUL JUNGSEONG ', 'T': 'HANGUL JONGSEONG '}[kind]
    for p in cands:
        try:
            c = unicodedata.lookup(pre + p)
            if c in modset: return c
        except KeyError: pass
    return {'L': 'ᄋ', 'V': 'ᅡ', 'T': ''}[kind]
def modern(g):
    if len(g) == 1 and not ('ᄀ' <= g <= 'ᇿ' or 'ꥠ' <= g <= '퟿'): return g
    L = [c for c in g if 'ᄀ' <= c <= 'ᅟ' or 'ꥠ' <= c <= '꥿']
    V = [c for c in g if 'ᅠ' <= c <= 'ᆧ' or 'ힰ' <= c <= 'ퟆ']
    T = [c for c in g if 'ᆨ' <= c <= 'ᇿ' or 'ퟋ' <= c <= 'ퟻ']
    if not L or not V: return g
    s = unicodedata.normalize('NFC', _near(L[0], MOD_L, 'L') + _near(V[0], MOD_V, 'V') + (_near(T[0], MOD_T, 'T') if T else ''))
    return s if len(s) == 1 else g

def labels_from(toks, out):
    """모델이 낸 띄어쓴 글을 글자 묶음 기준 '뒤 띄움' 표로. 묶음 안에 넣은 공백은 버리고 센다.
    모델이 글자를 바꾸면 공백을 뺀 두 글을 맞대어 같은 부분만 옮긴다."""
    cps = ''.join(toks); ends = set(); n = 0; pos2tok = []
    for ti, t in enumerate(toks): n += len(t); ends.add(n - 1); pos2tok += [ti] * len(t)
    o = ''; sp_after = set()
    for ch in out:
        if ch == ' ':
            if o: sp_after.add(len(o) - 1)
        else: o += ch
    mp = {j: j for j in range(len(o))} if o == cps else {a + q: b + q for a, b, s in difflib.SequenceMatcher(None, o, cps, autojunk=False).get_matching_blocks() for q in range(s)}
    lab = [0] * len(toks); inside = 0
    for j in sp_after:
        if j in mp:
            if mp[j] in ends: lab[pos2tok[mp[j]]] = 1
            else: inside += 1
    lab[-1] = 1
    return lab, inside

def score(P, Y):
    p = np.array(P) > 0; y = np.array(Y) > 0; tp = (p & y).sum(); pr = tp / max(1, p.sum()); rc = tp / max(1, y.sum())
    return {'정밀도': round(float(pr) * 100, 1), '재현율': round(float(rc) * 100, 1), 'F1': round(float(200 * pr * rc / max(1e-9, pr + rc)), 1)}

TESTS = {'뉴시삼대록 권5(장서각)': 'sp_test4.txt.gz', '금향졍긔(KOHICO)': 'sp_test_kohico4.txt.gz'}
DATA = {}
for k, fn in TESTS.items():
    d = [x for x in (prep(l) for l in gzip.open(SPD + fn, 'rt', encoding='utf-8')) if x[0]]
    pool = [g for t, _ in d for g in t]
    for r in SPC_NOISE:
        rnd = random.Random(7)
        DATA[f'{k} 오류{int(r * 100)}%'] = [([rnd.choice(pool) if rnd.random() < r else g for g in t], l) for t, l in d]
R = {}
def run(name, line_fn=None, all_fn=None):
    R[name] = {}
    for k, d in DATA.items():
        t0 = time.time()
        P = all_fn(d) if all_fn else sum((line_fn(t)[0] for t, _ in d), [])
        Y = [y for _, l in d for y in l]
        R[name][k] = score(P, Y) | {'초': round(time.time() - t0)}
        print(f'{name:22s} {k:28s} {R[name][k]}', flush=True)

def load_train():
    L = []
    for f in sorted(glob.glob(SPD + 'sp_train4_*of6.txt.gz')):
        L += gzip.open(f, 'rt', encoding='utf-8').read().split('\n')
    return [x for x in (prep(l) for l in L) if x[0]]

# ---- 지금 사이트 모델 ----
if 'site' in SPC_RUN:
    import onnxruntime as ort
    sess = ort.InferenceSession(requests.get(RAWG + 'web/spacer.wasm', timeout=120).content)
    SV = requests.get(RAWG + 'web/spacer_vocab.json', timeout=60).json(); SI = {g: i for i, g in enumerate(SV)}
    def site_all(d):   # 사이트처럼 행을 이어 붙여 한 흐름으로
        X = np.array([[SI.get(g, 1) for t, _ in d for g in t]], np.int64)
        P = list((sess.run(None, {'x': X})[0][0] > 0).astype(int)); e = 0
        for t, _ in d: e += len(t); P[e - 1] = 1
        return P
    run('지금 사이트 모델', all_fn=site_all)

# ---- PyKoSpacing v2 ----
if 'v2' in SPC_RUN or 'v2_mod' in SPC_RUN:
    import torch
    from pykospacing import Spacing
    # T4처럼 bf16을 못 하는 GPU(계산 능력 8 미만)에서는 float32로
    V2 = Spacing(backend='v2', device='cuda', dtype=None if torch.cuda.get_device_capability()[0] >= 8 else 'float32')._v2
    def v2_all(d, mod):
        T = [[modern(g) for g in t] if mod else t for t, _ in d]
        outs = V2.space([''.join(t) for t in T]); P = []
        for t, o in zip(T, outs): P += labels_from(t, o)[0]
        return P
    if 'v2' in SPC_RUN: run('PyKoSpacing v2 그대로', all_fn=lambda d: v2_all(d, False))
    if 'v2_mod' in SPC_RUN: run('PyKoSpacing v2 현대 음절로', all_fn=lambda d: v2_all(d, True))

# ---- PyKoSpacing v1 이어 학습(현대 음절로) ----
if 'v1ft' in SPC_RUN:
    import importlib.resources as ir, tensorflow as tf
    base = ir.files('pykospacing') / 'resources'
    w2i = json.load(open(str(base / 'dicts' / 'c2v.dic'))); ETC = w2i['__ETC__']; PAD = w2i['__PAD__']; B0 = w2i['«']; B1 = w2i['»']
    sm = tf.saved_model.load(str(base / 'models')); fn = sm.signatures['serving_default']
    VARS = [v for v in sm.variables if v.trainable and 'moving' not in v.name]
    enc = lambda chars: [w2i.get(c, ETC) for c in chars]
    mch = lambda t: [modern(g) if len(modern(g)) == 1 else '#' for g in t]
    tr = load_train(); Xtr = np.array(enc([c for t, _ in tr for c in mch(t)]), np.float32); Ytr = np.array([y for _, l in tr for y in l], np.float32)
    opt = tf.keras.optimizers.Adam(3e-4); LN = 198; BS = 64
    t0 = time.time()
    for st in range(1, V1_STEPS + 1):
        o = np.random.randint(0, len(Xtr) - LN, BS); x = np.full((BS, 200), PAD, np.float32); y = np.zeros((BS, 200), np.float32); w = np.zeros((BS, 200), np.float32)
        for i, a in enumerate(o): x[i, 0] = B0; x[i, 1:LN + 1] = Xtr[a:a + LN]; x[i, LN + 1] = B1; y[i, 1:LN + 1] = Ytr[a:a + LN]; w[i, 1:LN + 1] = 1
        with tf.GradientTape() as tp:
            p = fn(input_1=tf.constant(x))['output_0']
            loss = tf.reduce_sum(tf.keras.losses.binary_crossentropy(y[..., None], p[..., None]) * w) / w.sum()
        opt.apply_gradients(zip(tp.gradient(loss, VARS), VARS))
        if st % 500 == 0: print('v1 이어 학습', st, round(float(loss), 4), int(time.time() - t0), '초', flush=True)
    def v1_line(t):
        ch = mch(t); out = []
        for s in range(0, len(ch), LN):
            part = ch[s:s + LN]; x = np.full((1, 200), PAD, np.float32); x[0, 0] = B0; x[0, 1:len(part) + 1] = enc(part); x[0, len(part) + 1] = B1
            out += list((fn(input_1=tf.constant(x))['output_0'].numpy()[0][1:len(part) + 1] > 0.5).astype(int))
        out[-1] = 1; return out, 0
    run(f'PyKoSpacing v1 이어 학습({V1_STEPS}걸음)', line_fn=v1_line)

# ---- ByT5(옛한글 익힘) 인코더 + 뒤 띄움 판정 ----
if 'byt5' in SPC_RUN:
    import torch, torch.nn as nn
    from transformers import T5EncoderModel
    dev = 'cuda'; MAXB = 512
    BF16 = torch.cuda.get_device_capability()[0] >= 8   # T4면 float32로(느림)
    enc5 = T5EncoderModel.from_pretrained(BYT5_BASE).to(dev)
    head = nn.Linear(enc5.config.d_model, 1).to(dev)
    def to_bytes(toks):
        ids, last = [], []
        for g in toks:
            b = list(g.encode('utf-8')); ids += [x + 3 for x in b]; last.append(len(ids) - 1)
        return ids, last
    tr = load_train(); flat = [(g, y) for t, l in tr for g, y in zip(t, l)]
    def sample():
        a = random.randrange(0, len(flat) - 200); toks, labs = [], []; nb = 0
        for g, y in flat[a:a + 200]:
            nb += len(g.encode('utf-8'))
            if nb > MAXB - 1: break
            toks.append(g); labs.append(y)
        return toks, labs
    params = list(enc5.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, 1e-4, weight_decay=0.01)
    # 한 걸음에 24조각. bf16이 안 되는 GPU(T4)는 8조각씩 3번 모아서(메모리 절약, 배우는 양은 같음)
    ACC = globals().get('BYT5_ACC', 1 if BF16 else 3); BS = 24 // ACC
    if not BF16: enc5.gradient_checkpointing_enable()
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=BYT5_STEPS, pct_start=0.05)
    lossf = nn.BCEWithLogitsLoss(reduction='none'); t0 = time.time(); enc5.train()
    for st in range(1, BYT5_STEPS + 1):
      opt.zero_grad()
      for _a in range(ACC):
        batch = [sample() for _ in range(BS)]; ids = torch.zeros(BS, MAXB, dtype=torch.long); att = torch.zeros(BS, MAXB, dtype=torch.long)
        y = torch.zeros(BS, MAXB); w = torch.zeros(BS, MAXB)
        for i, (toks, labs) in enumerate(batch):
            b, last = to_bytes(toks); ids[i, :len(b)] = torch.tensor(b); att[i, :len(b)] = 1
            for j, yy in zip(last, labs): y[i, j] = yy; w[i, j] = 1
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=BF16):
            h = enc5(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
            z = head(h.float()).squeeze(-1)
        loss = (lossf(z, y.to(dev)) * w.to(dev)).sum() / w.sum()
        (loss / ACC).backward()
      torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
      if st % 500 == 0: print('ByT5 띄어쓰기 학습', st, round(loss.item(), 4), int(time.time() - t0), '초', flush=True)
    enc5.eval()
    @torch.no_grad()
    def byt5_line(t):
        out = []; s = 0
        while s < len(t):
            part = []; nb = 0
            for g in t[s:]:
                nb += len(g.encode('utf-8'))
                if nb > MAXB - 1: break
                part.append(g)
            b, last = to_bytes(part)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=BF16):
                z = head(enc5(input_ids=torch.tensor([b], device=dev)).last_hidden_state.float()).squeeze(-1)[0]
            out += [int(z[j] > 0) for j in last]; s += len(part)
        out[-1] = 1; return out, 0
    run(f'ByT5 옛한글 익힘+띄어쓰기({BYT5_STEPS}걸음)', line_fn=byt5_line)

stamp = time.strftime('%Y-%m-%d_%H%M')
out = ROOT + f'/기록/띄어쓰기_비교_{stamp}.json'
json.dump({'날짜': stamp, '시험': list(DATA), '결과': R}, open(out, 'w'), ensure_ascii=False, indent=1)
print('저장', out)
