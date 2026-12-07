# 판독 모델이 확신하는 자리는 언어 모델 보정이 뒤집지 못하게 하면 나아지는지 재기(Colab, 사이트에는 넣지 않음).
# 쓰는 법(셀): GL_A='p7'; exec(requests.get(RAW + 'training/probes/gate_lm_probe.py').text)
# 생각: 언어 모델은 흔한 표기 쪽으로 끌어당긴다(필사본 분석에서 디→지·듕→즁·내→ᄂᆡ가 보정을 켤 때만 생김).
#   그래서 빔 탐색에서 시간 칸(프레임)마다 판독 모델의 가장 높은 확률 p를 보고,
#     문턱 τ   : p ≥ τ인 칸에서는 언어 모델 점수를 빼고(세기 0), 아니면 사이트 세기 그대로
#     비례     : 세기 × min(1, (1 - p) / 0.5)  (p가 0.5 아래면 그대로, 1에 가까울수록 0으로)
#   를 사이트 보정(묶음별 세기, 채점용 언어 모델)과 나란히 채점한다.
# GL_TAU(기본 [0.6, 0.7, 0.8, 0.9]), GL_PAGES(기본 8): 작품마다 고르게 뽑을 면 수, GL_GROUPS: 묶음 고르기
# 결과: 묶음별 오류율, 작품별 나음·못함, 보정 탓으로 본 짝(디→지 등) 개수. '기록/보정문턱시험_<시각>.json'
import datetime, math, requests
EV_A = globals().get('GL_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
GL_TAU = globals().get('GL_TAU', [0.6, 0.7, 0.8, 0.9]); GL_PAGES = globals().get('GL_PAGES', 8)
GL_GROUPS = globals().get('GL_GROUPS', ['필사본', '완판', '경판'])
WATCH = [('디', '지'), ('듕', '즁'), ('내', 'ᄂᆡ'), ('대', 'ᄃᆡ'), ('하', 'ᄒᆞ'), ('믈', '물'), ('블', '불'), ('븡', '붕')]
WORKS = {'경판': [5, 6, 7, 9, 11, 13, 32, 39, 44, 30, 12, 33, 43, 37, 40, 18, 8], '완판': [15, 35, 36, 25], '필사본': [110, 117, 149, 150, 96, 23]}   # 앞 셀에서 EV_GROUPS를 남겼어도 전부
GE = EA['G']
exec('''
def beam_gate(lp, alpha, beta, tau=None, scale=False, Bw=10):
    beams = {'': [0.0, NEG]}
    pm = np.exp(lp.max(-1))
    for t in range(lp.shape[0]):
        row = lp[t]; cand = np.nonzero(row[1:] > THR)[0] + 1; nb = {}
        a = alpha
        if tau is not None and pm[t] >= tau: a = 0.0
        if scale: a = alpha * min(1.0, (1.0 - float(pm[t])) / 0.5)
        def get(k):
            e = nb.get(k)
            if e is None: e = nb[k] = [NEG, NEG]
            return e
        for pre, (pb, pn) in beams.items():
            tot = lse(pb, pn); e = get(pre); e[0] = lse(e[0], tot + float(row[0])); last = pre[-1] if pre else None
            ctx = (PAD + pre)[-(N - 1):]
            for i in cand:
                ch = CH[i - 1]; lc = float(row[i])
                lm = a * math.log(lmp(ctx, ch)) if a else 0.0
                if ch == last:
                    e = get(pre); e[1] = lse(e[1], pn + lc)
                    if pb > NEG:
                        f = get(pre + ch); f[1] = lse(f[1], pb + lc + lm + beta)
                else:
                    f = get(pre + ch); f[1] = lse(f[1], tot + lc + lm + beta)
        beams = dict(sorted(nb.items(), key=lambda kv: -lse(*kv[1]))[:Bw])
    return unicodedata.normalize('NFC', max(beams.items(), key=lambda kv: lse(*kv[1]))[0])
''', GE)
VARS = ['보정 없음', '사이트 보정'] + [f'문턱 {t}' for t in GL_TAU] + ['비례']

def read_face(crops):
    out = []
    with torch.no_grad():
        for cr in crops:
            pr = EA['svm'](torch.from_numpy(EA['prep_s'](cr))[None].to(DEV)).float()[0]
            lp = torch.log(pr.clamp_min(1e-9)).cpu().numpy(); k = lp.argmax(-1); m = lp.max(-1)
            out.append((EA['greedy'](lp), float(np.exp(m[k > 0]).mean()) if (k > 0).any() else 0.0, lp))
    txt = [x[0] for x in out]; conf = [x[1] for x in out]; nn_, rm = len(out), set()
    for k in range(min(2, nn_)):
        if not junk(txt[k], conf[k]): break
        rm.add(k)
    for k in range(nn_ - 1, max(nn_ - 3, -1), -1):
        if k in rm or not junk(txt[k], conf[k]): break
        rm.add(k)
    keep = [out[k] for k in range(nn_) if k not in rm]
    lens = [len(B['G'](x[0])) for x in keep]
    if not keep or all(x < 3 for x in lens[:6]) or float(np.median(lens)) < 8 or np.mean(conf) < 0.55: return None
    return keep

def variants(keep, ab):
    al, be = ab; r = {'보정 없음': [x[0] for x in keep], '사이트 보정': [GE['beam'](x[2], al, be) for x in keep]}
    for t in GL_TAU: r[f'문턱 {t}'] = [GE['beam_gate'](x[2], al, be, tau=t) for x in keep]
    r['비례'] = [GE['beam_gate'](x[2], al, be, scale=True) for x in keep]
    return r

R = []; WC = {v: collections.Counter() for v in VARS}
for grp in GL_GROUPS:
    ab = SITE_AB[grp]; pilsa = grp == '필사본'
    for n in WORKS[grp]:
        work = find_work(n)
        if not work: continue
        name = nfc(os.path.basename(work)); t0 = time.time()
        GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
        P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
        pick = sorted({round(i * (len(inner) - 1) / max(1, GL_PAGES - 1)) for i in range(GL_PAGES)}) if len(inner) > GL_PAGES else range(len(inner))
        err = collections.Counter(); nref = 0
        for i in pick:
            try: g = inner[i][1]()
            except Exception: continue
            faces = B['pilsa_faces'](g) if pilsa else [(B['norm_width'](im), side, None) for im, side, _ in B['split_spread'](g)]
            for im, side, crops in faces:
                if crops is None:
                    try: t, bt, cols = B['segment'](im)[:3]
                    except Exception: continue
                    crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
                if len(crops) < 6: continue
                keep = read_face(crops)
                if not keep: continue
                A = [t for x in keep for t in toks(x[0])]
                if len(A) < 20: continue
                s, e, d = locate([vocab.get(x, -1) for x in A], Gi); ref = GT[s:e]
                if d / max(1, len(ref)) > 0.4: continue
                nref += len(ref)
                for v, lines in variants(keep, ab).items():
                    H = [t for l in lines for t in toks(l)]; err[v] += Lv.distance(H, ref)
                    for op in Lv.opcodes(H, ref):
                        if op.tag != 'replace': continue
                        for a_, b_ in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)):
                            if (ref[b_], H[a_]) in WATCH: WC[v][ref[b_] + '→' + H[a_]] += 1
        if not nref: continue
        r = {'묶음': grp, '작품': name, '정답 글자': nref, **{v: round(100 * err[v] / nref, 2) for v in VARS}, '걸린 초': round(time.time() - t0)}
        R.append(r); print(f"[{grp}] {name} {nref}자  " + '  '.join(f'{v} {r[v]}' for v in VARS) + f"  ({r['걸린 초']}초)", flush=True)

print('\n[묶음별 글자 오류율] 글자 가중 / 사이트 보정보다 나은 작품·못한 작품')
SUM = {}
for grp in GL_GROUPS:
    rs = [r for r in R if r['묶음'] == grp and r['사이트 보정'] < 15]
    if not rs: continue
    tot = sum(r['정답 글자'] for r in rs); SUM[grp] = {}
    print(f'  {grp} ({len(rs)}작품, {tot}자)')
    for v in VARS:
        x = sum(r[v] * r['정답 글자'] for r in rs) / tot; SUM[grp][v] = round(x, 2)
        wl = '' if v in ('보정 없음', '사이트 보정') else f"   나음 {sum(r[v] < r['사이트 보정'] for r in rs)} / 못함 {sum(r[v] > r['사이트 보정'] for r in rs)}"
        print(f'    {v:10s} {x:6.2f}%' + wl)
print('\n[보정이 흔한 표기로 끌어당긴 짝] 정답→판독 개수')
for v in VARS: print(f'  {v:10s} ' + '  '.join(f'{k} {c}' for k, c in sorted(WC[v].items())))
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/보정문턱시험_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'모델': EV_A, '묶음': SUM, '작품': R, '짝': {v: dict(WC[v]) for v in VARS}}, open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
