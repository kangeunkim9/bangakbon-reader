# 옛한글 띄어쓰기 모델: 글자(음절 묶음)마다 '뒤에 띄움' 확률을 맞히는 작은 1차원 합성곱 모델
import gzip, re, json, random, time, collections, sys, unicodedata
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(2); random.seed(0); torch.manual_seed(0)
S = globals().get('SP_DIR', './')   # 자료(sp_train4.txt.gz 등)가 있는 폴더
CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
PUNCT = re.compile(r'[.,?!:;·…\-]')
def prep(line):
    """한 줄 → (글자 목록, 뒤 띄움 0/1 목록). 문장부호는 판독문에 없으니 뺀다."""
    line = PUNCT.sub(' ', unicodedata.normalize('NFC', line)); line = re.sub(r' +', ' ', line).strip()
    toks, lab = [], []
    for g in CL.findall(line):
        if g == ' ':
            if lab: lab[-1] = 1
        else: toks.append(g); lab.append(0)
    if lab: lab[-1] = 1
    return toks, lab
tr = [prep(l) for l in gzip.open(S + 'sp_train4.txt.gz', 'rt').read().split('\n')]
te = [prep(l) for l in gzip.open(S + 'sp_test4.txt.gz', 'rt').read().split('\n')]
te2 = [prep(l) for l in gzip.open(S + 'sp_test_kohico4.txt.gz', 'rt').read().split('\n')]
cnt = collections.Counter(g for t, _ in tr for g in t)
V = ['<pad>', '<unk>'] + [g for g, c in cnt.most_common() if c >= 3][:6000]
idx = {g: i for i, g in enumerate(V)}
print('글자 종류', len(V), '학습 글자', sum(len(t) for t, _ in tr), flush=True)
# 줄들을 이어 붙여 하나의 긴 흐름으로 만든 뒤 고정 길이로 자른다 (판독문도 행을 이어 붙여 넣으므로)
def stream(data):
    X = np.array([idx.get(g, 1) for t, _ in data for g in t], np.int64)
    Y = np.array([y for _, l in data for y in l], np.float32); return X, Y
Xtr, Ytr = stream(tr); Xte, Yte = stream(te); Xte2, Yte2 = stream(te2)
class Spacer(nn.Module):
    def __init__(s, n, e=64, h=128):
        super().__init__(); s.emb = nn.Embedding(n, e)
        s.c = nn.ModuleList([nn.Conv1d(e, h, 5, padding=2)] + [nn.Conv1d(h, h, 5, padding=2 * d, dilation=d) for d in (2, 4)])
        s.out = nn.Conv1d(h, 1, 1)
    def forward(s, x):           # x: (B, T) 글자 번호 → (B, T) 띄움 점수(로짓)
        z = s.emb(x).transpose(1, 2)
        for i, c in enumerate(s.c):
            y = torch.relu(c(z)); z = y + z if i else y
        return s.out(z).squeeze(1)
m = Spacer(len(V)); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
T = 256; BS = 64; steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
lossf = nn.BCEWithLogitsLoss()
def evaluate(Xte=Xte, Yte=Yte):
    m.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(Xte), 4096):
            P.append(torch.sigmoid(m(torch.from_numpy(Xte[None, i:i + 4096]))).numpy()[0])
    p = np.concatenate(P) > 0.5; y = Yte > 0.5
    tp = (p & y).sum(); prec = tp / max(1, p.sum()); rec = tp / max(1, y.sum())
    m.train(); return (p == y).mean(), prec, rec, 2 * prec * rec / max(1e-9, prec + rec)
t0 = time.time()
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.05)
for st in range(1, steps + 1):
    o = np.random.randint(0, len(Xtr) - T, BS)
    x = torch.from_numpy(np.stack([Xtr[a:a + T] for a in o])); y = torch.from_numpy(np.stack([Ytr[a:a + T] for a in o]))
    if random.random() < 0.3: x = torch.where(torch.rand_like(x, dtype=torch.float) < 0.03, torch.ones_like(x), x)  # 판독 오류 흉내: 몇 글자를 모르는 글자로
    loss = lossf(m(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if st % 1000 == 0 or st == steps:
        a2, p2, r2, f2 = evaluate(Xte2, Yte2); a, p, r, f = evaluate(); print(f'  금향 시험: 정확도 {a2*100:.2f}% F1 {f2*100:.1f}%', end=' / ');print(f'{st} loss {loss.item():.3f}  시험: 글자별 정확도 {a*100:.2f}%  띄움 정밀도 {p*100:.1f}% 재현율 {r*100:.1f}% F1 {f*100:.1f}%  {time.time()-t0:.0f}s', flush=True)
torch.save({'state': m.state_dict(), 'vocab': V}, S + 'spacer4.pt')
m.eval(); torch.onnx.export(m, torch.zeros(1, 50, dtype=torch.long), S + 'spacer4.onnx', input_names=['x'], output_names=['y'], dynamic_axes={'x': {1: 't'}, 'y': {1: 't'}}, opset_version=17, dynamo=False)
json.dump(V, open(S + 'spacer4_vocab.json', 'w'), ensure_ascii=False)
# 예시
def space(line):
    toks, _ = prep(line.replace(' ', '')); x = torch.tensor([[idx.get(g, 1) for g in toks]])
    with torch.no_grad(): p = torch.sigmoid(m(x))[0].numpy()
    return ''.join(g + (' ' if p[i] > 0.5 else '') for i, g in enumerate(toks)).strip()
for t, l in te[:5]:
    print('정답:', ''.join(g + (' ' if y else '') for g, y in zip(t, l)).strip()[:120]); print('모델:', space(''.join(t))[:120]); print()
