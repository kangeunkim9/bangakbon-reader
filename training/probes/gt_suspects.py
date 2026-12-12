# 검증 작품 정답(전사)에서 고쳐야 할 것 같은 자리 찾기(Colab, 학습 없음). 사람이 원문과 대조해 고치도록 목록만 만든다.
# 쓰는 법(셀): GS_A='p7'; GS_GROUPS=['경판','완판','필사본']; GS_PAGES=0; exec(requests.get(RAW + 'training/probes/gt_suspects.py').text)
#   GS_PAGES=0이면 모든 면, 숫자면 작품마다 그만큼 고르게. GS_ONLY=[6,149]처럼 작품 번호만 골라 돌릴 수도 있다.
# 찾는 것
#   1) 정답에 빠진 행: 판독 모델이 또렷하게 읽은 행이 정답의 그 근처 어디에도 없음(전사할 때 한 행을 건너뛴 것)
#   2) 정답 글자 의심: 앞뒤가 다 맞는데 한 글자만 다르고, 보정 없이 읽은 것과 보정한 것이 같으며 행 확신도가 높은 곳
#      (정답 오타일 수도, 모델 오류일 수도 있다. 사람이 원문을 보고 가린다)
#   3) 정답에 맞춰지지 않은 면: 면 전체가 정답과 40% 넘게 어긋남(정답에 그 면이 없거나 순서가 다름)
# 결과: 드라이브 '8_검증용_작품/정답_의심_자리_<시각>.xlsx' (정답 문장이 들어 있으므로 드라이브에만 둔다)
#   '확인' 칸에 정답 틀림 / 판독 틀림 / 모르겠음을 적고, 정답 파일을 고친 뒤 '고침' 칸에 표시하면 된다.
import datetime, requests
EV_A = globals().get('GS_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []; EV_GROUPS = globals().get('GS_GROUPS', ['경판', '완판', '필사본'])
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
GS_PAGES = globals().get('GS_PAGES', 0); GS_ONLY = globals().get('GS_ONLY', None); GS_SKIP = globals().get('GS_SKIP', [43])
GS_CONF = globals().get('GS_CONF', 0.97)   # 글자 의심으로 올릴 행 확신도 문턱
GE = EA['G']
try:
    import openpyxl
except ImportError:
    import subprocess; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'openpyxl'], check=False)
import pandas as pd

def modern(sy):
    d = unicodedata.normalize('NFD', sy); L = re.match('[ᄀ-ᅟꥠ-ꥼ]+', d); r = d[L.end():] if L else d
    V = re.match('[ᅠ-ᆧힰ-ퟆ]+', r); T = r[V.end():] if V else r; L = L.group() if L else ''; V = V.group() if V else ''
    V = V.replace('ᆞ', 'ᅡ').replace('ᆡ', 'ᅢ')
    if L in ('ᄃ', 'ᄐ') and V[:1] in ('ᅵ', 'ᅣ', 'ᅧ', 'ᅭ', 'ᅲ'): L = {'ᄃ': 'ᄌ', 'ᄐ': 'ᄎ'}[L]
    if L in ('ᄉ', 'ᄌ', 'ᄎ') and V in ('ᅣ', 'ᅧ', 'ᅭ', 'ᅲ', 'ᅤ', 'ᅨ'): V = {'ᅣ': 'ᅡ', 'ᅧ': 'ᅥ', 'ᅭ': 'ᅩ', 'ᅲ': 'ᅮ', 'ᅤ': 'ᅢ', 'ᅨ': 'ᅦ'}[V]
    if L in ('ᄆ', 'ᄇ', 'ᄑ') and V == 'ᅳ': V = 'ᅮ'
    return L + V + T

def gt_index(files):
    """정답 글자 목록과, 글자마다 (파일 이름, 파일 안 줄 번호)"""
    T, SRC = [], []
    for gf in files:
        nm = nfc(os.path.basename(gf))
        for ln, line in enumerate(EA['read_gt']([gf]).split('\n'), 1):
            ts = toks(line); T += ts; SRC += [(nm, ln)] * len(ts)
    return T, SRC

def read_face(crops, AB):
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
    keep = [k for k in range(nn_) if k not in rm]
    return keep, [toks(txt[k]) for k in keep], [toks(GE['beam'](out[k][2], *AB)) for k in keep], [conf[k] for k in keep]

def save_retry(fn_, write):
    """드라이브 연결이 몇 시간 만에 끊기는 일이 있어서, 저장이 안 되면 다시 연결하고 한 번 더 해 본다"""
    try: return write(fn_)
    except OSError as ex:
        print('  저장 실패, 드라이브를 다시 연결함:', ex, flush=True)
        from google.colab import drive; drive.mount('/content/drive', force_remount=True); os.makedirs(os.path.dirname(fn_), exist_ok=True)
        return write(fn_)

def local_copy(work):
    """작품 폴더를 런타임 디스크에 복사해 두고 읽는다(긴 작품을 읽는 도중 드라이브 연결이 끊겨 면을 못 읽는 일을 막음)"""
    import shutil
    dst = '/content/gs_cache/' + os.path.basename(work)
    if not os.path.exists(dst + '/.done'):
        shutil.rmtree(dst, ignore_errors=True); shutil.copytree(work, dst); open(dst + '/.done', 'w').close()
    return dst

def grams(t, n=3): return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}

ROWS, FACEBAD, SUM = [], [], []
# 작품 하나가 끝날 때마다 드라이브에 따로 저장해 두고, 다시 돌리면 끝난 작품은 건너뛴다(런타임이 끊겨도 이어서 할 수 있게)
PART = ROOT + f'/기록/정답의심_부분_{EV_A}'; os.makedirs(PART, exist_ok=True)
GS_RESUME = globals().get('GS_RESUME', True)
works = [(n, g) for g in EV_GROUPS for n in WORKS[g] if n not in GS_SKIP and (GS_ONLY is None or n in GS_ONLY)]
for n, grp in works:
    AB = SITE_AB.get(grp, (0.3, 1.0)); pilsa = grp == '필사본'
    work = find_work(n)
    if not work: print(n, '폴더를 못 찾음'); continue
    name = nfc(os.path.basename(work)); t0 = time.time(); pf = f'{PART}/{n}.json'
    if GS_RESUME and os.path.exists(pf) and GS_PAGES == 0:
        D = json.load(open(pf)); ROWS += D['rows']; FACEBAD += D['facebad']; SUM.append(D['sum']); print('이미 끝남:', D['sum'], flush=True); continue
    r0, f0 = len(ROWS), len(FACEBAD)
    if globals().get('GS_LOCAL', True): work = local_copy(work)
    GT, SRC = gt_index(gt_files(work)); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
    pick = range(len(inner)) if not GS_PAGES or len(inner) <= GS_PAGES else sorted({round(i * (len(inner) - 1) / max(1, GS_PAGES - 1)) for i in range(GS_PAGES)})
    cnt = collections.Counter(); start = 0; pt = f'{PART}/{n}_중간.json'
    # 큰 작품(옥루몽 등)은 몇 시간 걸려 런타임이 끊기기도 해서, 면 30개마다 중간 결과를 저장하고 이어서 한다
    if GS_RESUME and GS_PAGES == 0 and os.path.exists(pt):
        D = json.load(open(pt)); ROWS += D['rows']; FACEBAD += D['facebad']; cnt.update(D['cnt']); start = D['next']
        print(f'  {name}: 면 {start}/{len(pick)}까지 해 둔 것을 이어서 함', flush=True)
    for pi, i in enumerate(pick):
        if pi < start: continue
        if GS_PAGES == 0 and pi and pi % 30 == 0:
            save_retry(pt, lambda f: json.dump({'rows': ROWS[r0:], 'facebad': FACEBAD[f0:], 'cnt': dict(cnt), 'next': pi}, open(f, 'w'), ensure_ascii=False))
        pname, opener = inner[i]
        try: g = opener()
        except Exception as ex: print('  못 읽은 면', pname, ex); continue
        faces = B['pilsa_faces'](g) if pilsa else [(B['norm_width'](im), side, None) for im, side, _ in B['split_spread'](g)]
        for im, side, crops in faces:
            if crops is None:
                try: t, bt, cols = B['segment'](im)[:3]
                except Exception: continue
                crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
            fname = pname + (' ' + side if side else '')
            if len(crops) < 6: continue
            keep, L0, L1, CF = read_face(crops, AB)
            A = [t for l in L1 for t in l]
            if len(A) < 20: continue
            s_, e_, d_ = locate([vocab.get(x, -1) for x in A], Gi); ref = GT[s_:e_]; cnt['면'] += 1
            if d_ / max(1, len(ref)) > 0.4:
                FACEBAD.append({'작품': name, '면': fname, '어긋난 정도': round(d_ / max(1, len(ref)), 2), '판독 첫머리': ''.join(A[:30]),
                                '맞춰 본 정답 자리': '%s %d줄' % SRC[s_] if s_ < len(SRC) else ''}); cnt['맞지 않는 면'] += 1; continue
            row = [k for k, l in enumerate(L1) for _ in l]; off = [0]
            for l in L1: off.append(off[-1] + len(l))
            a2r = [0] * len(A); ops = list(Lv.opcodes(A, ref))
            for op in ops:
                for x in range(op.src_start, op.src_end):
                    a2r[x] = min(op.dest_start + (x - op.src_start), max(op.dest_start, op.dest_end - 1)) if op.tag in ('equal', 'replace') else op.dest_start
            where = lambda r: ('%s' % SRC[s_ + r][0], SRC[s_ + r][1]) if s_ + r < len(SRC) else ('', 0)
            # 1) 정답에 빠진 행
            win = grams(GT[max(0, s_ - 400):e_ + 400]); missing = set()
            for k, l in enumerate(L1):
                if len(l) < 6 or CF[k] < 0.9: continue
                seg = ref[a2r[off[k]]:a2r[off[k + 1] - 1] + 1]; e = Lv.distance(l, seg)
                gl = grams(l)
                if e >= 0.6 * len(l) and gl and len(gl & win) / len(gl) < 0.3:
                    missing.add(k); f, ln = where(a2r[off[k]])
                    prev = ''.join(ref[a2r[off[k - 1]]:a2r[off[k] - 1] + 1]) if k > 0 and L1[k - 1] else ''
                    ROWS.append({'작품': name, '묶음': grp, '면': fname, '행(오른쪽부터)': keep[k] + 1, '종류': '정답에 빠진 행',
                                 '판독': ''.join(l), '정답(그 자리)': ''.join(seg), '앞 행 정답': prev[-15:], '정답(앞뒤 포함)': ''.join(ref[max(0, a2r[off[k]] - 10):a2r[off[k + 1] - 1] + 11]),
                                 '정답 파일': f, '줄': ln, '행 확신도': round(CF[k], 3), '표기 차이': '', '확인': '', '고침': ''}); cnt['빠진 행'] += 1
            # 2) 정답 글자 의심: 한 자리만 다르고 앞뒤 2글자씩 맞음
            for j, op in enumerate(ops):
                if op.tag == 'equal': continue
                na, nb = op.src_end - op.src_start, op.dest_end - op.dest_start
                if na > 1 or nb > 1: continue
                pv = ops[j - 1] if j > 0 else None; nx = ops[j + 1] if j + 1 < len(ops) else None
                if not (pv and pv.tag == 'equal' and pv.src_end - pv.src_start >= 2 and nx and nx.tag == 'equal' and nx.src_end - nx.src_start >= 2): continue
                ai = op.src_start if na else max(0, op.src_start - 1); k = row[ai]
                if k in missing or CF[k] < GS_CONF or L0[k] != L1[k]: continue
                gch = ref[op.dest_start] if nb else ''; och = A[op.src_start] if na else ''
                kind = '정답 글자 다름' if na and nb else ('정답에 글자 없음' if na else '정답에 글자 더 있음')
                f, ln = where(op.dest_start)
                ROWS.append({'작품': name, '묶음': grp, '면': fname, '행(오른쪽부터)': keep[k] + 1, '종류': kind,
                             '판독': och, '정답(그 자리)': gch, '앞 행 정답': '', '정답(앞뒤 포함)': ''.join(ref[max(0, op.dest_start - 6):op.dest_start]) + '[' + gch + ']' + ''.join(ref[op.dest_end:op.dest_end + 6]),
                             '정답 파일': f, '줄': ln, '행 확신도': round(CF[k], 3), '표기 차이': 'O' if gch and och and modern(gch) == modern(och) else '',
                             '확인': '', '고침': ''}); cnt['글자 의심'] += 1
    SUM.append({'작품': name, '묶음': grp, '본 면': cnt['면'], '맞지 않는 면': cnt['맞지 않는 면'], '빠진 행': cnt['빠진 행'], '글자 의심': cnt['글자 의심'], '걸린 초': round(time.time() - t0)})
    print(SUM[-1], flush=True)
    if GS_PAGES == 0: save_retry(pf, lambda f: json.dump({'sum': SUM[-1], 'rows': ROWS[r0:], 'facebad': FACEBAD[f0:]}, open(f, 'w'), ensure_ascii=False))
stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M')
fn = glob.glob(ROOT + '/8_*')[0] + f'/정답_의심_자리_{stamp}.xlsx'
def _xl(f):
    with pd.ExcelWriter(f) as w:
        pd.DataFrame(SUM).to_excel(w, sheet_name='작품별', index=False)
        pd.DataFrame(ROWS).to_excel(w, sheet_name='의심 자리', index=False)
        pd.DataFrame(FACEBAD).to_excel(w, sheet_name='맞지 않는 면', index=False)
save_retry(fn, _xl)
print('\n빠진 행', sum(s['빠진 행'] for s in SUM), ' 글자 의심', sum(s['글자 의심'] for s in SUM), ' 맞지 않는 면', len(FACEBAD))
print('저장', fn)
