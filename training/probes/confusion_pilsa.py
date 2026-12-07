# 필사본에서 판독기가 어떤 글자를 무엇으로 잘못 읽는지 세기(Colab, 학습 없음).
# 쓰는 법(셀): CF_A='p7'; exec(requests.get(RAW + 'training/probes/confusion_pilsa.py').text)
# 검증 필사본 6종에서 면을 고르게 뽑아(CF_PAGES, 기본 12) 사이트와 같은 행 나누기·보정(0.2, 0.6, 채점용 언어 모델)으로 읽고,
# 정답과 글자(음절) 단위로 맞춘 뒤 틀린 곳을 나눠 센다.
#   1) 오류 종류: 바꿔 읽음 / 빠뜨림 / 더 읽음
#   2) 바꿔 읽은 음절이 어디가 다른지: 첫소리·가운데소리·끝소리 가운데 하나만 / 둘 이상(전혀 다른 글자)
#      가운데소리에서 ᆞ(아래아)가 걸린 것은 따로 센다
#   3) 행마다 오류율: 한 행이 통째로 무너진 경우(행 오류율 50% 넘음)가 전체 오류에서 차지하는 몫(행 나누기 문제의 어림)
#   4) 자주 틀리는 짝(정답→판독) 상위 CF_TOP개, 자모 짝 상위, 작품별 오류율
# 결과: '기록/필사본_오류분석_<시각>.json'. 정답 문장은 남기지 않고 글자 짝과 개수만 남긴다.
import datetime, requests
EV_A = globals().get('CF_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []; EV_GROUPS = ['필사본']
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
CF_PAGES = globals().get('CF_PAGES', 12); CF_TOP = globals().get('CF_TOP', 40)
CF_GREEDY = globals().get('CF_GREEDY', False)   # True면 보정 없이 판독 모델만으로 읽은 것을 센다(보정 탓인지 가르려고)
GE = EA['G']; AB = SITE_AB['필사본']

def parts(s):
    d = unicodedata.normalize('NFD', s); L = re.match('[ᄀ-ᅟꥠ-ꥼ]+', d); r = d[L.end():] if L else d
    V = re.match('[ᅠ-ᆧힰ-ퟆ]+', r); T = r[V.end():] if V else r
    return (L.group() if L else '', V.group() if V else '', T)

C = collections.Counter(); PAIR = collections.Counter(); JAMO = collections.Counter(); KIND = collections.Counter(); W = []
LINE_ERR = [0, 0]   # [무너진 행의 오류 수, 전체 오류 수]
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
    return [x[0] for x in keep] if CF_GREEDY else [GE['beam'](x[2], *AB) for x in keep]

for n in WORKS['필사본']:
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
        for im, side, crops in B['pilsa_faces'](g):
            if crops is None:
                try: t, bt, cols = B['segment'](im)[:3]
                except Exception: continue
                crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
            if len(crops) < 6: continue
            lines = read_face(crops)
            if not lines: continue
            LT = [toks(x) for x in lines]; A = [t for l in LT for t in l]
            if len(A) < 20: continue
            s, e, d = locate([vocab.get(x, -1) for x in A], Gi)
            ref = GT[s:e]
            if d / max(1, len(ref)) > 0.4: continue
            # 판독 글자마다 어느 행인지
            row = [k for k, l in enumerate(LT) for _ in l]; rerr = collections.Counter(); rlen = collections.Counter(len(l) for l in LT)
            rlen = {k: len(l) for k, l in enumerate(LT)}; errs = []
            for op in Lv.opcodes(A, ref):
                tag, i1, i2, j1, j2 = op.tag, op.src_start, op.src_end, op.dest_start, op.dest_end
                if tag == 'equal': continue
                if tag == 'replace':
                    for a_, b_ in zip(range(i1, i2), range(j1, j2)): errs.append(('바꿔 읽음', row[a_], ref[b_], A[a_]))
                    for a_ in range(i1 + (j2 - j1), i2): errs.append(('더 읽음', row[a_], '', A[a_]))
                    for b_ in range(j1 + (i2 - i1), j2): errs.append(('빠뜨림', row[min(i1, len(A) - 1)], ref[b_], ''))
                elif tag == 'delete':
                    for a_ in range(i1, i2): errs.append(('더 읽음', row[a_], '', A[a_]))
                else:
                    for b_ in range(j1, j2): errs.append(('빠뜨림', row[min(i1, len(A) - 1)], ref[b_], ''))
            for k_, r_, gch, och in errs: rerr[r_] += 1
            bad = {r_ for r_, c_ in rerr.items() if c_ / max(1, rlen.get(r_, 1)) > 0.5}
            for k_, r_, gch, och in errs:
                KIND[k_] += 1; wc['오류'] += 1; LINE_ERR[1] += 1
                if r_ in bad: LINE_ERR[0] += 1; continue   # 무너진 행의 오류는 글자 짝 세기에서 뺀다
                if k_ != '바꿔 읽음': PAIR[(gch or '∅', och or '∅')] += 1; continue
                PAIR[(gch, och)] += 1; pg, po = parts(gch), parts(och); diff = [x for x in range(3) if pg[x] != po[x]]
                if len(diff) == 1:
                    lab = ['첫소리', '가운데소리', '끝소리'][diff[0]]
                    if diff[0] == 1 and ('ᆞ' in pg[1] + po[1] or 'ᆢ' in pg[1] + po[1]): lab += '(ᆞ 관련)'
                    C[lab] += 1; JAMO[(lab.split('(')[0], pg[diff[0]] or '∅', po[diff[0]] or '∅')] += 1
                else: C['둘 이상 다름'] += 1
            wc['글자'] += len(ref)
    if wc['글자']: W.append({'작품': name, '정답 글자': wc['글자'], '오류율': round(100 * wc['오류'] / wc['글자'], 2), '걸린 초': round(time.time() - t0)})
    print(W[-1] if W else name, flush=True)

tot = sum(KIND.values()); ng = sum(w['정답 글자'] for w in W)
print(f'\n필사본 {len(W)}종, 정답 {ng}자, 오류 {tot}개 (오류율 {100 * tot / max(1, ng):.2f}%, ' + ('보정 없음' if CF_GREEDY else f'보정 {AB}') + ')')
print('1) 오류 종류:', ', '.join(f'{k} {v}({100 * v / tot:.0f}%)' for k, v in KIND.most_common()))
print(f'3) 한 행이 통째로 무너진 곳(행 오류율 50% 넘음)의 오류: {LINE_ERR[0]}개({100 * LINE_ERR[0] / max(1, tot):.0f}%) → 아래 세기에서는 뺌')
sub = sum(C.values())
print('2) 바꿔 읽은 음절에서 다른 곳:', ', '.join(f'{k} {v}({100 * v / max(1, sub):.0f}%)' for k, v in C.most_common()))
print(f'4) 자주 틀리는 짝(정답 → 판독) 상위 {CF_TOP}:')
for (a, b), v in PAIR.most_common(CF_TOP): print(f'   {a} → {b}  {v}')
print('   자모 짝 상위 25:')
for (lab, a, b), v in JAMO.most_common(25): print(f'   [{lab}] {a} → {b}  {v}')
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/필사본_오류분석{"_보정없음" if CF_GREEDY else ""}_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'모델': EV_A, '보정': AB, '작품': W, '오류 종류': dict(KIND), '무너진 행 오류': LINE_ERR, '다른 곳': dict(C),
           '짝': [[a, b, v] for (a, b), v in PAIR.most_common(300)], '자모 짝': [[l, a, b, v] for (l, a, b), v in JAMO.most_common(200)]},
          open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
