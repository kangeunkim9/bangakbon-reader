# 원문이 정답 전체를 덮는지 보는 스크립트(Colab). 원문 면을 고르게 몇 장 읽어 정답 어디에 해당하는지 찾는다.
# 첫 면이 정답 앞머리에, 끝 면이 정답 끝에 닿고 면 순서대로 위치가 늘어나면 원문이 다 들어간 것으로 본다.
# 쓰는 법: CC_NUMS=[37, 54]; CC_PAGES=8; exec(requests.get(RAW + 'training/cover_check.py').text)
import requests
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
EV_A = EV_B = globals().get('CC_MODEL', 'p5'); EV_LM = False
_s = requests.get(RAWG + 'training/eval_set.py', timeout=60).text
exec(_s[:_s.index('def eval_work')])
CC_NUMS = globals().get('CC_NUMS', []); CC_PAGES = globals().get('CC_PAGES', 8)
for n in CC_NUMS:
    work = find_work(n)
    if not work: print(f'[{n}] 폴더 없음', flush=True); continue
    name = nfc(os.path.basename(work))
    GT = toks(EA['read_gt'](gt_files(work))); m = len(GT)
    vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); L = len(P)
    pick = sorted({round(i * (L - 1) / max(1, CC_PAGES - 1)) for i in range(CC_PAGES)})
    # 앞뒤 몇 면은 표지·빈 면일 수 있어서 둘째·끝에서 둘째 면도 본다
    pick = sorted(set(pick) | {1, 2, L - 2, L - 3} & set(range(L)))
    pilsa = '필사본' in name or '판종미상' in name
    split = B['split_spread_paper'] if pilsa else B['split_spread']
    out = []
    for i in pick:
        pname, opener = P[i]
        try: g = opener()
        except Exception: continue
        for im, side, _ in split(g):
            r = face_texts(B['norm_width'](im))
            if not r: continue
            A = [x for s in r[EV_A] for x in toks(s)]
            if len(A) < 20: continue
            s, e, d = locate([vocab.get(x, -1) for x in A], Gi)
            out.append((i, side, round(100 * s / max(1, m)), round(100 * e / max(1, m)), round(100 * d / max(1, e - s), 1)))
    good = [o for o in out if o[4] < 30]
    first = min((o[2] for o in good), default=None); last = max((o[3] for o in good), default=None)
    print(f'[{n}] {name[:40]}  원문 {L}면, 정답 {m}자 | 맞는 면 {len(good)}/{len(out)} | 정답 덮는 범위 {first}%~{last}%', flush=True)
    print('   ' + ' '.join(f'{i}{("" if not sd else sd[0])}:{a}-{b}%({c})' for i, sd, a, b, c in out), flush=True)
