# 판독 모델이 어디서 틀리는지 묶음(경판본·완판본·필사본)마다 세기(Colab, 학습 없음). confusion_pilsa.py를 세 묶음으로 넓힌 것.
# 쓰는 법(셀): OE_A='p7'; OE_GROUPS=['경판','완판','필사본']; exec(requests.get(RAW + 'training/probes/ocr_errors.py').text)
# 검증 작품에서 면을 고르게 뽑아(OE_PAGES, 기본 8) 사이트와 같은 행 나누기·묶음별 보정 세기(경판 0.3·1.0, 완판 0.1·0.3, 필사본 0.2·0.6)로 읽고,
# 보정 없이(판독 모델만) 읽은 것도 함께 정답과 맞춰 센다.
#   1) 오류 종류: 바꿔 읽음 / 빠뜨림 / 더 읽음, 한 행이 통째로 무너진 곳(행 나누기 문제 어림)의 몫
#   2) 바꿔 읽은 음절: 첫·가운데·끝소리 하나만 다름 / 둘 이상 다름, 그 가운데 '표기 차이'(옛 표기와 새 표기: ᆞ/ㅏ, 디/지, 믈/물, 샹/상 등)
#   3) 보정이 고친 오류와 보정이 만든 오류
#   4) 자주 틀리는 짝, 작품별 오류율
# 결과: '기록/판독_오류분석_<시각>.json'. 정답 문장은 남기지 않고 글자 짝과 개수만 남긴다.
import datetime, requests
EV_A = globals().get('OE_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []; EV_GROUPS = globals().get('OE_GROUPS', ['경판', '완판', '필사본'])
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
CF_PAGES = globals().get('OE_PAGES', 8); CF_TOP = globals().get('OE_TOP', 30)
GE = EA['G']
# 정답 판본이 원문과 어긋나 오류율이 비정상인 작품(43. 쌍주기연: 정답은 16장본, 원문은 33장본)은 빼고 센다
OE_SKIP = globals().get('OE_SKIP', [43])

def parts(s):
    d = unicodedata.normalize('NFD', s); L = re.match('[ᄀ-ᅟꥠ-ꥼ]+', d); r = d[L.end():] if L else d
    V = re.match('[ᅠ-ᆧힰ-ퟆ]+', r); T = r[V.end():] if V else r
    return (L.group() if L else '', V.group() if V else '', T)

# 옛 표기와 새 표기 차이(판독기가 원문 표기를 새 표기 쪽으로 읽은 것)를 가르려고 음절을 '새 표기'로 눌러 본다
def modern(sy):
    L, V, T = parts(sy)
    V = V.replace('ᆞ', 'ᅡ').replace('ᆡ', 'ᅢ').replace('ᆢ', 'ᅳ')
    if L in ('ᄃ', 'ᄐ') and V[:1] in ('ᅵ', 'ᅣ', 'ᅧ', 'ᅭ', 'ᅲ'): L = {'ᄃ': 'ᄌ', 'ᄐ': 'ᄎ'}[L]          # 구개음화(디→지)
    if L in ('ᄉ', 'ᄌ', 'ᄎ') and V in ('ᅣ', 'ᅧ', 'ᅭ', 'ᅲ', 'ᅤ', 'ᅨ'): V = {'ᅣ': 'ᅡ', 'ᅧ': 'ᅥ', 'ᅭ': 'ᅩ', 'ᅲ': 'ᅮ', 'ᅤ': 'ᅢ', 'ᅨ': 'ᅦ'}[V]   # 샹→상, 쇼→소
    if L in ('ᄆ', 'ᄇ', 'ᄑ') and V == 'ᅳ': V = 'ᅮ'                                                      # 원순모음화(믈→물)
    if V == 'ᅴ' and L not in ('ᄋ', ''): V = 'ᅵ'
    return L + V + T
def run_reads(crops):
    """행 그림들을 판독 모델로 읽어 (보정 없음, 사이트 보정) 두 판을 돌려준다. 앞뒤 잡행은 첫 판독으로 거른다"""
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
    return {'보정 없음': [x[0] for x in keep], '보정': [GE['beam'](x[2], *AB) for x in keep]}
def diff_ops(A, ref, row):
    errs = []
    for op in Lv.opcodes(A, ref):
        tag, i1, i2, j1, j2 = op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end
        if tag == 'equal': continue
        if tag == 'replace':
            for a_, b_ in zip(range(i1, i2), range(j1, j2)): errs.append(('바꿔 읽음', row[a_], ref[b_], A[a_], b_))
            for a_ in range(i1 + (j2 - j1), i2): errs.append(('더 읽음', row[a_], '', A[a_], j2))
            for b_ in range(j1 + (i2 - i1), j2): errs.append(('빠뜨림', row[min(i1, len(A) - 1)], ref[b_], '', b_))
        elif tag == 'delete':
            for a_ in range(i1, i2): errs.append(('더 읽음', row[a_], '', A[a_], j1))
        else:
            for b_ in range(j1, j2): errs.append(('빠뜨림', row[min(i1, len(A) - 1)], ref[b_], '', b_))
    return errs
RES = {}
for grp in EV_GROUPS:
    AB = SITE_AB.get(grp, (0.3, 1.0)); pilsa = grp == '필사본'
    S = {v: dict(KIND=collections.Counter(), C=collections.Counter(), PAIR=collections.Counter(), JAMO=collections.Counter(), LINE=[0, 0], N=0) for v in ('보정 없음', '보정')}
    FIX = collections.Counter(); W = []
    for n in WORKS[grp]:
        if n in OE_SKIP: continue
        work = find_work(n)
        if not work: continue
        name = nfc(os.path.basename(work)); t0 = time.time()
        GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
        P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
        pick = sorted({round(i * (len(inner) - 1) / max(1, CF_PAGES - 1)) for i in range(CF_PAGES)}) if len(inner) > CF_PAGES else range(len(inner))
        wc = collections.Counter()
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
                R2 = run_reads(crops)
                if not R2: continue
                LT = {v: [toks(x) for x in R2[v]] for v in R2}; A0 = [t for l in LT['보정'] for t in l]
                if len(A0) < 20: continue
                s_, e_, d_ = locate([vocab.get(x, -1) for x in A0], Gi); ref = GT[s_:e_]
                if d_ / max(1, len(ref)) > 0.4: continue
                wrong = {}
                for v in ('보정 없음', '보정'):
                    A = [t for l in LT[v] for t in l]; row = [k for k, l in enumerate(LT[v]) for _ in l]; rlen = {k: len(l) for k, l in enumerate(LT[v])}
                    errs = diff_ops(A, ref, row); rerr = collections.Counter(r_ for _, r_, *_ in errs)
                    bad = {r_ for r_, c_ in rerr.items() if c_ / max(1, rlen.get(r_, 1)) > 0.5}
                    D = S[v]; D['N'] += len(ref); wrong[v] = set()
                    for k_, r_, gch, och, pos in errs:
                        D['KIND'][k_] += 1; D['LINE'][1] += 1; wrong[v].add(pos)
                        if v == '보정': wc['오류'] += 1
                        if r_ in bad: D['LINE'][0] += 1; continue
                        D['PAIR'][(gch or '∅', och or '∅')] += 1
                        if k_ != '바꿔 읽음': continue
                        if modern(gch) == modern(och): D['C']['표기 차이(옛 표기↔새 표기)'] += 1; continue
                        pg, po = parts(gch), parts(och); dif = [x for x in range(3) if pg[x] != po[x]]
                        if len(dif) == 1:
                            lab = ['첫소리', '가운데소리', '끝소리'][dif[0]]; D['C'][lab] += 1; D['JAMO'][(lab, pg[dif[0]] or '∅', po[dif[0]] or '∅')] += 1
                        else: D['C']['둘 이상 다름'] += 1
                FIX['보정이 고친 자리'] += len(wrong['보정 없음'] - wrong['보정']); FIX['보정이 새로 틀린 자리'] += len(wrong['보정'] - wrong['보정 없음'])
                wc['글자'] += len(ref)
        if wc['글자']: W.append({'작품': name, '정답 글자': wc['글자'], '오류율': round(100 * wc['오류'] / wc['글자'], 2), '걸린 초': round(time.time() - t0)}); print(grp, W[-1], flush=True)
    out = {'보정 세기': AB, '작품': W, '보정 효과': dict(FIX)}
    print(f'\n===== {grp} {len(W)}종 (보정 {AB})  보정이 고친 자리 {FIX["보정이 고친 자리"]}, 보정이 새로 틀린 자리 {FIX["보정이 새로 틀린 자리"]}')
    for v in ('보정 없음', '보정'):
        D = S[v]; tot = sum(D['KIND'].values()); sub = sum(D['C'].values())
        print(f'  [{v}] 오류율 {100 * tot / max(1, D["N"]):.2f}% (정답 {D["N"]}자, 오류 {tot})  ' + ', '.join(f'{k} {c}({100 * c / max(1, tot):.0f}%)' for k, c in D['KIND'].most_common()) + f'  무너진 행 몫 {100 * D["LINE"][0] / max(1, tot):.0f}%')
        print('     바꿔 읽은 음절: ' + ', '.join(f'{k} {c}({100 * c / max(1, sub):.0f}%)' for k, c in D['C'].most_common()))
        print('     자주 틀리는 짝(정답→판독): ' + ', '.join(f'{a}→{b} {c}' for (a, b), c in D['PAIR'].most_common(CF_TOP)))
        out[v] = {'오류율': round(100 * tot / max(1, D['N']), 2), '정답 글자': D['N'], '오류 종류': dict(D['KIND']), '무너진 행 오류': D['LINE'], '다른 곳': dict(D['C']),
                  '짝': [[a, b, c] for (a, b), c in D['PAIR'].most_common(200)], '자모 짝': [[l, a, b, c] for (l, a, b), c in D['JAMO'].most_common(100)]}
    RES[grp] = out
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/판독_오류분석_{EV_A}_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'모델': EV_A, '작품마다 면': CF_PAGES, '묶음': RES}, open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
