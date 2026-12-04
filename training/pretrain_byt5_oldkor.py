# ByT5-small에 옛한글을 먼저 익히는 학습(분야 적응 사전학습, Colab).
# ByT5가 처음 배운 방식(본문 군데군데를 가리고 가린 부분을 맞히기, span corruption)을 그대로 쓰고,
# 글만 옛한글 말뭉치(build_oldkor_corpus.py가 만든 4_말뭉치_비공개/byt5_oldkor/corpus.jsonl.gz)로 바꾼다.
# 검증 작품과 시험 면은 말뭉치를 만들 때 이미 뺐다.
#
# 쓰는 법
#   !pip -q install transformers==4.46.3
#   !wget -q -O pretrain_byt5_oldkor.py https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/pretrain_byt5_oldkor.py
#   !python pretrain_byt5_oldkor.py                  # 말뭉치를 처음부터 끝까지 한 번(EPOCHS=1)
#   시간만 재 보려면 !STEPS=100 python pretrain_byt5_oldkor.py
#   런타임이 끊기면 같은 명령을 다시 실행하면 저장된 걸음부터 이어 감(1_모델/byt5_oldkor/ckpt.pt)
# 결과: 1_모델/byt5_oldkor/model (한자 병기 학습에서 BASE로 씀), 기록/byt5_oldkor_<날짜시각>.json
import os, re, json, gzip, random, time, math, datetime
import numpy as np, torch

ROOT = os.environ.get('ROOT', '/content/drive/MyDrive/방각본_판독기')
CORPUS = ROOT + '/4_말뭉치_비공개/byt5_oldkor/corpus.jsonl.gz'
OUT = ROOT + '/1_모델/byt5_oldkor'
LOG = ROOT + '/기록'
BASE = os.environ.get('BASE', 'google/byt5-small')
MAXB = int(os.environ.get('MAXB', 512))      # 한 조각 최대 바이트
BATCH = int(os.environ.get('BATCH', 16))
EPOCHS = float(os.environ.get('EPOCHS', 1))
STEPS = int(os.environ.get('STEPS', 0))
NOISE = 0.15                                  # 가리는 비율(T5·ByT5와 같음)
SPAN = 6                                      # 가리는 덩이 평균 길이(글자). 옛한글 한 글자는 보통 3~9바이트
LR = float(os.environ.get('LR', 3e-4))
random.seed(0); np.random.seed(0); torch.manual_seed(0)

def chunks_of(text):
    """MAXB 바이트 안에서 줄바꿈·띄어쓰기 자리에서 자른 조각들"""
    out = []; cur = ''; nb = 0
    for piece in re.split(r'(\s+)', text):
        b = len(piece.encode('utf-8'))
        if nb + b > MAXB and cur.strip():
            out.append(cur.strip()); cur = ''; nb = 0
        if b > MAXB:                           # 띄어쓰기 없는 긴 행은 글자 단위로 자름
            for ch in piece:
                cb = len(ch.encode('utf-8'))
                if nb + cb > MAXB: out.append(cur); cur = ''; nb = 0
                cur += ch; nb += cb
            continue
        cur += piece; nb += b
    if cur.strip(): out.append(cur.strip())
    return [c for c in out if len(c) >= 8]

GC = re.compile('[\u1100-\u115f\ua960-\ua97c]+[\u1160-\u11a7\ud7b0-\ud7c6]+[\u11a8-\u11ff\ud7cb-\ud7fb]*'
                '|[\uac00-\ud7a3][\u11a8-\u11ff\ud7cb-\ud7fb]*|.', re.S)

def corrupt(text, rng):
    """글자 단위로 덩이를 골라 가림. 입력: 가린 자리에 표지(sentinel), 정답: 표지+가린 글자들"""
    chars = GC.findall(text); n = len(chars)           # 옛한글 음절이 쪼개지지 않게 글자 덩이 단위로
    nn = min(n - 1, max(1, int(round(n * NOISE))))
    ns = max(1, min(int(round(nn / SPAN)), nn, n - nn))
    # T5와 같은 방식: 가릴 길이와 안 가릴 길이를 각각 ns덩이로 무작위로 나눠 번갈아 둠
    def split(total, k):
        cuts = sorted(rng.sample(range(1, total), k - 1)) if k > 1 else []
        p = [0] + cuts + [total]; return [p[i + 1] - p[i] for i in range(k)]
    noise_l, keep_l = split(nn, ns), split(n - nn, ns)
    inp, tgt = [], []; i = 0
    for s, (kl, nl) in enumerate(zip(keep_l, noise_l)):
        sid = 259 + (s % 125)
        inp += [b + 3 for b in ''.join(chars[i:i + kl]).encode('utf-8')]; i += kl
        inp.append(sid); tgt.append(sid)
        tgt += [b + 3 for b in ''.join(chars[i:i + nl]).encode('utf-8')]; i += nl
    inp += [b + 3 for b in ''.join(chars[i:]).encode('utf-8')]
    return inp + [1], tgt + [1]

def main():
    t0 = time.time()
    ch = []; src = {}
    for l in gzip.open(CORPUS, 'rt', encoding='utf-8'):
        r = json.loads(l)
        for c in chunks_of(r['t']): ch.append(c); src[r['src']] = src.get(r['src'], 0) + 1
    random.shuffle(ch)
    nval = min(2000, len(ch) // 100); val, train = ch[:nval], ch[nval:]
    print(f'조각 {len(ch)}개 (출처별 {src}), 학습 {len(train)}, 확인용 {nval}, {time.time()-t0:.0f}초', flush=True)

    from transformers import T5ForConditionalGeneration
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    bf16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] >= 8
    model = T5ForConditionalGeneration.from_pretrained(BASE).to(dev)
    if not bf16: model.gradient_checkpointing_enable()
    MICRO = int(os.environ.get('MICRO', BATCH if bf16 else 4))
    steps = STEPS or int(math.ceil(len(train) / BATCH * EPOCHS))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * max(0.05, 1 - s / steps))
    os.makedirs(OUT, exist_ok=True); CK = OUT + '/ckpt.pt'; k = 0
    if os.path.exists(CK):
        ck = torch.load(CK, map_location=dev)
        if ck.get('steps') == steps and ck.get('n') == len(train):
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sch.load_state_dict(ck['sch']); k = ck['k']
            print(f'이어서 학습: {k}걸음부터', flush=True)
        del ck

    def batch_of(texts, rng):
        pairs = [corrupt(t, rng) for t in texts]
        L = max(len(a) for a, _ in pairs); T = max(len(b) for _, b in pairs)
        x = torch.zeros(len(pairs), L, dtype=torch.long); xm = torch.zeros_like(x)
        y = torch.full((len(pairs), T), -100, dtype=torch.long)
        for i, (a, b) in enumerate(pairs):
            x[i, :len(a)] = torch.tensor(a); xm[i, :len(a)] = 1; y[i, :len(b)] = torch.tensor(b)
        return x.to(dev), xm.to(dev), y.to(dev)

    @torch.no_grad()
    def val_loss():
        model.eval(); rng = random.Random(123); tot = 0; n = 0
        for i in range(0, len(val), 32):
            x, xm, y = batch_of(val[i:i + 32], rng)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                tot += model(input_ids=x, attention_mask=xm, labels=y).loss.item(); n += 1
        model.train(); return tot / max(n, 1)

    v0 = val_loss() if k == 0 else None
    if v0 is not None: print(f'시작 전 확인용 손실 {v0:.4f}', flush=True)
    print(f'학습 {steps}걸음(한 걸음 {BATCH}조각, {MICRO}조각씩), 장치 {dev}, bf16={bf16}', flush=True)
    model.train(); ema = None; t1 = time.time(); k0 = k
    nb = int(math.ceil(len(train) / BATCH))
    while k < steps:
        i = (k % nb) * BATCH; rng = random.Random(k)
        b = train[i:i + BATCH]; opt.zero_grad(); tot = 0
        for m in range(0, len(b), MICRO):
            x, xm, y = batch_of(b[m:m + MICRO], rng)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                loss = model(input_ids=x, attention_mask=xm, labels=y).loss
            (loss * len(b[m:m + MICRO]) / len(b)).backward(); tot += loss.item() * len(b[m:m + MICRO]) / len(b)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); k += 1
        ema = tot if ema is None else 0.98 * ema + 0.02 * tot
        if k % 50 == 0:
            el = time.time() - t1
            print(f'{k}/{steps} 손실 {ema:.4f}  {el/60:.1f}분 (남은 {el/(k-k0)*(steps-k)/60:.0f}분쯤)', flush=True)
        if k % 500 == 0 or k == steps:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sch': sch.state_dict(),
                        'k': k, 'steps': steps, 'n': len(train)}, CK + '.tmp')
            os.replace(CK + '.tmp', CK)
        if k % 2000 == 0 and k < steps: print(f'  확인용 손실 {val_loss():.4f}', flush=True)
    v1 = val_loss(); print(f'끝난 뒤 확인용 손실 {v1:.4f}' + (f' (시작 전 {v0:.4f})' if v0 else ''), flush=True)
    model.save_pretrained(OUT + '/model')
    os.makedirs(LOG, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
    json.dump({'날짜': stamp, '모델': BASE, '걸음': steps, '학습조각': len(train), '출처별조각': src,
               '확인용손실_시작': v0, '확인용손실_끝': v1, '걸린분': round((time.time() - t0) / 60, 1)},
              open(f'{LOG}/byt5_oldkor_{stamp}.json', 'w'), ensure_ascii=False, indent=1)
    print('저장:', OUT + '/model')

if __name__ == '__main__':
    main()
