# 검증 세트로 판독 모델 두 개를 나란히 채점하는 스크립트(Colab). 학습은 하지 않는다.
# 쓰는 법(셀): EV_A='p4'; EV_B='p5'; exec(requests.get(RAW + 'training/eval_set.py').text)
#   EV_PAGES(기본 12): 작품마다 고르게 뽑아 읽을 원문 면(사진·PDF 쪽) 수. 표지·끝 면은 빼고 고른다.
# 하는 일
#   1) 드라이브 '8_검증용_작품' 아래에서 아래 WORKS 번호의 작품 폴더를 찾는다(완성본·보완 필요 어디든).
#   2) 뽑은 면을 사이트와 같은 방식으로 나누고(펼친 면 나누기, 행 나누기) 두 모델로 똑같은 행 그림을 읽는다(언어 모델 보정 없이).
#      표지·빈 면 거르기와 가장자리 잡행 빼기는 첫 모델(EV_A)의 판독으로 정하고 두 모델에 똑같이 쓴다.
#   3) 면마다 판독문이 작품 정답 어디에 해당하는지 찾아(앞뒤가 자유로운 편집 거리 정렬) 그 구간과 글자 오류율을 잰다.
#      구간은 첫 모델로 정하고, 두 모델 모두 같은 구간과 비교한다. 첫 모델 오류율이 40%를 넘는 면은 정답에 없는 면으로 보고 뺀다.
#   4) 작품별, 묶음별(경판·완판·필사본) 오류율을 찍고 '기록/검증세트_<A>_<B>.json'과 .tsv로 남긴다.
# 채점은 eval_book.py와 같이 한글 글자(옛한글 포함)만 센다. 정답 문장은 저장소에 올리지 않는다.
import os, re, json, time, glob, collections, unicodedata, requests
import numpy as np
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
ROOT = '/content/drive/MyDrive/방각본_판독기'
nfc = lambda s: unicodedata.normalize('NFC', s)
EV_A = globals().get('EV_A', 'p4'); EV_B = globals().get('EV_B', 'p5'); EV_PAGES = globals().get('EV_PAGES', 12)

# 묶음별 작품 번호(검증용_작품_목록 시트의 폴더 번호). 학습에 쓴 판본은 넣지 않는다.
WORKS = {
    '경판': [5, 6, 7, 9, 11, 13, 32, 39, 44, 30, 12, 33, 43, 37, 40, 18, 8],
    '완판': [15, 35, 36],
    '필사본': [110, 117, 149, 150, 96, 23],
}

_src = requests.get(RAWG + 'training/eval_book.py', timeout=60).text
_src = _src[:_src.index('# ---- 완성본 한꺼번에 ----')]
def _load(tag):
    E = {'__name__': 'evset_' + tag}
    exec(_src.replace("'/1_모델/svtrv2_model_p1.pt'", f"'/1_모델/svtrv2_model_{tag}.pt'"), E)
    return E
EA = _load(EV_A); EB = _load(EV_B)
B, torch, DEV, Lv, toks = EA['B'], EA['torch'], EA['DEV'], EA['Lv'], EA['toks']
junk = EA['junk']

def run_model(E, crops):
    out = []
    with torch.no_grad():
        for cr in crops:
            pr = E['svm'](torch.from_numpy(E['prep_s'](cr))[None].to(DEV)).float()[0]
            lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy()
            k = lp.argmax(-1); m = lp.max(-1)
            out.append((E['greedy'](lp), float(np.exp(m[k > 0]).mean()) if (k > 0).any() else 0.0))
    return out

def face_texts(im):
    """면 하나 → (A 판독 행들, B 판독 행들) 또는 None(표지·빈 면). 거르는 규칙은 eval_book.read_book과 같다."""
    try: t, bt, cols = B['segment'](im)[:3]
    except Exception: return None
    if len(cols) < 6: return None
    crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
    ra = run_model(EA, crops); txt = [x for x, _ in ra]; conf = [c for _, c in ra]
    nn, rm = len(txt), set()
    for k in range(min(2, nn)):
        if not junk(txt[k], conf[k]): break
        rm.add(k)
    for k in range(nn - 1, max(nn - 3, -1), -1):
        if k in rm or not junk(txt[k], conf[k]): break
        rm.add(k)
    keep = [k for k in range(nn) if k not in rm]
    lens = [len(B['G'](txt[k])) for k in keep]
    if not keep or all(x < 3 for x in lens[:6]) or float(np.median(lens)) < 8 or np.mean(conf) < 0.55: return None
    rb = run_model(EB, [crops[k] for k in keep])
    return [txt[k] for k in keep], [x for x, _ in rb]

def locate(O, Gi):
    """O(판독 글자 번호 목록)가 정답 Gi(글자 번호 배열) 어디에 가장 잘 맞는지: 앞뒤가 자유로운 편집 거리. (시작, 끝, 거리)"""
    m = len(Gi); idx = np.arange(m + 1)
    D = np.zeros(m + 1, np.int64); S = idx.copy()          # S: 그 칸까지 온 정렬이 정답 어디에서 시작했는지
    for o in O:
        sub = D[:-1] + (Gi != o); dl = D[1:] + 1
        T = np.empty(m + 1, np.int64); TS = np.empty(m + 1, np.int64)
        T[0] = D[0] + 1; TS[0] = S[0]
        pick = sub <= dl
        T[1:] = np.where(pick, sub, dl); TS[1:] = np.where(pick, S[:-1], S[1:])
        v = T - idx; mn = np.minimum.accumulate(v)                # 같은 행 안의 삽입(정답 글자 건너뛰기)
        pos = np.maximum.accumulate(np.where(v == mn, idx, 0))
        D = mn + idx; S = TS[pos]
    e = int(np.argmin(D)); return int(S[e]), e, int(D[e])

def find_work(n):
    V = glob.glob(ROOT + '/8_*')[0]
    c = [d for d in glob.glob(V + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    return c[0] if c else None

def gt_files(work):
    fs = [os.path.join(work, f) for f in os.listdir(work) if f.lower().endswith('.txt') and not re.search('출처|넣는|메모|^_', nfc(f))]
    return sorted(fs, key=EA['natkey'])

def eval_work(n, group):
    work = find_work(n)
    if not work: print(f'[{n}] 폴더를 못 찾음', flush=True); return None
    name = nfc(os.path.basename(work)); pilsa = group == '필사본'
    GT = toks(EA['read_gt'](gt_files(work)))
    vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work)
    inner = P[1:-1] if len(P) > 4 else P
    pick = sorted({round(i * (len(inner) - 1) / max(1, EV_PAGES - 1)) for i in range(EV_PAGES)}) if len(inner) > EV_PAGES else range(len(inner))
    split = B['split_spread_paper'] if pilsa else B['split_spread']
    rows, t0 = [], time.time()
    for i in pick:
        pname, opener = inner[i]
        try: g = opener()
        except Exception as ex: print('  못 읽은 면', pname, ex, flush=True); continue
        for im, side, _ in split(g):
            r = face_texts(B['norm_width'](im))
            if not r: continue
            ta, tb = r; A = [x for s in ta for x in toks(s)]; Bt = [x for s in tb for x in toks(s)]
            if len(A) < 20: continue
            s, e, d = locate([vocab.get(x, -1) for x in A], Gi)
            ref = GT[s:e]; L = max(1, len(ref))
            ea = Lv.distance(A, ref); eb = Lv.distance(Bt, ref)
            rows.append({'면': pname + (' ' + side if side else ''), '정답 글자': len(ref), EV_A: ea, EV_B: eb, '정답에 없음': ea / L > 0.4})
    ok = [r for r in rows if not r['정답에 없음']]
    n_ref = sum(r['정답 글자'] for r in ok)
    res = {'번호': n, '작품': name, '묶음': group, '읽은 면': len(rows), '채점 면': len(ok), '정답 글자': n_ref,
           EV_A: round(100 * sum(r[EV_A] for r in ok) / max(1, n_ref), 2), EV_B: round(100 * sum(r[EV_B] for r in ok) / max(1, n_ref), 2),
           '뺀 면': [r['면'] for r in rows if r['정답에 없음']], '면별': rows, '걸린 초': round(time.time() - t0)}
    print(f'[{group}] {name}: 면 {len(ok)}/{len(rows)}, 정답 {n_ref}자  {EV_A} {res[EV_A]:.2f}%  {EV_B} {res[EV_B]:.2f}%  ({res["걸린 초"]}초)', flush=True)
    return res

if True:   # 셀에서 exec로 바로 돈다
    R = []
    for grp, ns in WORKS.items():
        for n in ns:
            try:
                r = eval_work(n, grp)
                if r: R.append(r)
            except Exception as ex:
                print(f'[{n}] 실패: {ex}', flush=True)
    print(f'\n[묶음별 글자 오류율, 언어 모델 보정 없이]   {EV_A}   {EV_B}   (작품 수, 채점 글자)')
    SUM = {}
    for grp in WORKS:
        rs = [r for r in R if r['묶음'] == grp and r['정답 글자'] > 0]
        if not rs: continue
        na = sum(r[EV_A] * r['정답 글자'] for r in rs) / sum(r['정답 글자'] for r in rs)
        nb = sum(r[EV_B] * r['정답 글자'] for r in rs) / sum(r['정답 글자'] for r in rs)
        ma = sum(r[EV_A] for r in rs) / len(rs); mb = sum(r[EV_B] for r in rs) / len(rs)
        SUM[grp] = {'작품 수': len(rs), '채점 글자': sum(r['정답 글자'] for r in rs), '글자 가중': [round(na, 2), round(nb, 2)], '작품 평균': [round(ma, 2), round(mb, 2)]}
        print(f'  {grp:4s} 글자 가중 {na:6.2f}% {nb:6.2f}%   작품 평균 {ma:6.2f}% {mb:6.2f}%   ({len(rs)}작품, {SUM[grp]["채점 글자"]}자)', flush=True)
    os.makedirs(ROOT + '/기록', exist_ok=True)
    out = ROOT + f'/기록/검증세트_{EV_A}_{EV_B}'
    json.dump({'모델': [EV_A, EV_B], '작품마다 뽑은 면': EV_PAGES, '묶음': SUM, '작품': R}, open(out + '.json', 'w'), ensure_ascii=False, indent=1)
    with open(out + '.tsv', 'w', encoding='utf-8') as f:
        f.write(f'묶음\t번호\t작품\t채점 면\t뺀 면\t정답 글자\t{EV_A}\t{EV_B}\n')
        for r in R: f.write(f"{r['묶음']}\t{r['번호']}\t{r['작품']}\t{r['채점 면']}\t{len(r['뺀 면'])}\t{r['정답 글자']}\t{r[EV_A]}\t{r[EV_B]}\n")
    print('저장', out + '.json / .tsv', flush=True)
