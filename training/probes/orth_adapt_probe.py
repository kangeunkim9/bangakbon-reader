# 앞 면에서 고친 표기를 다음 면에 반영하면 오류가 얼마나 주는지 재기(Colab, 학습 없음).
# 쓰는 법(셀): OA_A='p11'; EV_LMFILE=ROOT+'/4_말뭉치_비공개/lm7_pilsa_eval_1215.gz'; exec(requests.get(RAW + 'training/probes/orth_adapt_probe.py').text)
# 이용자가 책을 앞에서부터 차례로 읽고 고친다고 보고, 검증 필사본마다 이어진 면 OA_PAGES개(기본 12)를 사이트 보정(0.2, 0.6)으로 읽는다.
# 면 i를 채점할 때는 면 0..i-1에서 '판독 → 정답'으로 고친 짝만 배워서 면 i의 판독문에 바꿔 넣는다(정답을 미리 보지 않음).
#   표기만: 옛 표기·새 표기 차이(하↔ᄒᆞ, 소↔쇼, 샹↔상, 믈↔물 등, ocr_errors.py의 modern()이 같은 짝)만 배운다
#   모든 짝: 글자 짝이면 무엇이든 배운다(비교용)
# 배운 짝은 '고친 수 ≥ OA_MIN(기본 2)'이고 '고친 수 / (고친 수 + 그 글자를 그대로 둔 수) ≥ OA_RATIO(기본 0.6)'일 때만 쓴다.
# 결과: 작품별 오류율(그대로 / 표기만 / 모든 짝), 반영해서 고친 자리와 새로 틀린 자리, 자주 쓴 짝. '기록/표기_반영_시험_<모델>_<시각>.json'. 정답 문장은 남기지 않는다.
import datetime, requests
EV_A = globals().get('OA_A', 'p11'); EV_B = EV_A; EV_LM = True; EV_AB = []; EV_GROUPS = ['필사본']
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
_oe = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/probes/ocr_errors.py', timeout=60).text
exec(_oe[_oe.index('def parts('):_oe.index('RES = {}')])   # parts, modern, run_reads, diff_ops
GE = EA['G']; AB = SITE_AB['필사본']
OA_PAGES = globals().get('OA_PAGES', 12); OA_MIN = globals().get('OA_MIN', 2); OA_RATIO = globals().get('OA_RATIO', 0.6)
MODES = ('그대로', '표기만', '모든 짝')

def learn(A, ref, fix, keep):
    """판독 A를 정답 ref로 고친 짝(판독 글자 → 정답 글자)과 그대로 둔 글자를 센다"""
    for op in Lv.opcodes(A, ref):
        if op.tag == 'equal':
            for a_ in range(op.src_start, op.src_end): keep[A[a_]] += 1
        elif op.tag == 'replace' and op.src_end - op.src_start == op.dest_end - op.dest_start:
            for a_, b_ in zip(range(op.src_start, op.src_end), range(op.dest_start, op.dest_end)): fix[(A[a_], ref[b_])] += 1
def rules(fix, keep, ortho):
    best = {}
    for (o, g), c in fix.items():
        if ortho and modern(o) != modern(g): continue
        if c < OA_MIN or c / (c + keep[o]) < OA_RATIO: continue
        if o not in best or c > fix[(o, best[o])]: best[o] = g
    return best

W = []; TOT = {m: [0, 0] for m in MODES}; GAIN = collections.Counter(); USED = collections.Counter()
for n in WORKS['필사본']:
    work = find_work(n)
    if not work: continue
    name = nfc(os.path.basename(work)); t0 = time.time()
    GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
    fix = {True: collections.Counter(), False: collections.Counter()}; keep = collections.Counter()
    wc = {m: [0, 0] for m in MODES}; used_pages = 0
    for i in range(len(inner)):
        if used_pages >= OA_PAGES: break
        try: g = inner[i][1]()
        except Exception: continue
        for im, side, crops in B['pilsa_faces'](g):
            if len(crops) < 6: continue
            R2 = run_reads(crops)
            if not R2: continue
            A = [t for l in R2['보정'] for t in toks(l)]
            if len(A) < 20: continue
            s_, e_, d_ = locate([vocab.get(x, -1) for x in A], Gi); ref = GT[s_:e_]
            if d_ / max(1, len(ref)) > 0.4: continue
            outs = {'그대로': A}
            for m, ortho in (('표기만', True), ('모든 짝', False)):
                rl = rules(fix[True] if ortho else fix[False], keep, ortho)
                outs[m] = [rl.get(x, x) for x in A]
                if m == '표기만':
                    for x in A:
                        if x in rl: USED[(x, rl[x])] += 1
            e0 = set()
            for m in MODES:
                d = Lv.distance(outs[m], ref); wc[m][0] += d; wc[m][1] += len(ref)
            ops0 = {(o.src_start, o.dest_start) for o in Lv.opcodes(A, ref) if o.tag != 'equal'}
            ops1 = {(o.src_start, o.dest_start) for o in Lv.opcodes(outs['표기만'], ref) if o.tag != 'equal'}
            GAIN['반영해서 고친 자리'] += len(ops0 - ops1); GAIN['반영해서 새로 틀린 자리'] += len(ops1 - ops0)
            learn(A, ref, fix[True], keep); fix[False] = fix[True]   # 이용자가 고친 것은 판독문 그대로에서 배운다(같은 짝 목록, 거르는 기준만 다름)
            used_pages += 1
    if wc['그대로'][1]:
        row = {'작품': name, '면': used_pages, '정답 글자': wc['그대로'][1], **{m: round(100 * wc[m][0] / wc[m][1], 2) for m in MODES}, '걸린 초': round(time.time() - t0)}
        W.append(row); print(row, flush=True)
        for m in MODES: TOT[m][0] += wc[m][0]; TOT[m][1] += wc[m][1]
print(f'\n===== 필사본 {len(W)}종, 이어진 면 {OA_PAGES}개, 보정 {AB}, 배우는 기준 고친 수≥{OA_MIN}·비율≥{OA_RATIO}')
for m in MODES: print(f'  {m:6s} {100 * TOT[m][0] / max(1, TOT[m][1]):.2f}%' + (f'   그대로보다 나은 작품 {sum(r[m] < r["그대로"] for r in W)} / 못한 작품 {sum(r[m] > r["그대로"] for r in W)}' if m != '그대로' else ''))
print('  표기만:', dict(GAIN)); print('  자주 쓴 짝(판독→고침):', ', '.join(f'{a}→{b} {c}' for (a, b), c in USED.most_common(30)))
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/표기_반영_시험_{EV_A}_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'모델': EV_A, '면': OA_PAGES, '기준': [OA_MIN, OA_RATIO], '작품': W, '합계': {m: round(100 * TOT[m][0] / max(1, TOT[m][1]), 2) for m in MODES}, '표기만': dict(GAIN),
           '짝': [[a, b, c] for (a, b), c in USED.most_common(100)]}, open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
