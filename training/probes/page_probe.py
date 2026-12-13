# 오류율이 유난히 높은 작품의 면을 하나씩 들여다보기(Colab, 학습 없음).
# 쓰는 법(셀): PP_A='p7'; PP_WORKS=[(6,'경판'),(149,'필사본')]; PP_PAGES=16; exec(requests.get(RAW + 'training/probes/page_probe.py').text)
#   PP_FACES=['0002_004a']: 그 면만 골라 행마다 본다
# 작품마다 면을 고르게 뽑아(PP_PAGES) 사이트와 같은 행 나누기·보정 세기로 읽고
#   1) 면별 오류율(보정 없음/보정), 행 수, 평균 확신도, 정답에 맞춰지지 않아 뺀 면
#   2) 가장 나쁜 면(PP_SHOW, 기본 3)은 행마다 판독과 정답을 나란히 찍고, 판독 모델이 본 행 그림을 오른쪽부터 이어 붙인 그림과
#      면 전체 그림을 화면에 띄운다(드라이브 '기록/판독_면진단/'에도 저장. 원문 그림이라 저장소에는 올리지 않는다)
#   3) 작품 전체로 행 오류가 몰리는지(행 하나에 오류가 많은 '무너진 행'), 행 길이·확신도와 오류의 관계
import datetime, requests
from PIL import Image, ImageDraw
EV_A = globals().get('PP_A', 'p7'); EV_B = EV_A; EV_LM = True; EV_AB = []
PP_WORKS = globals().get('PP_WORKS', [(6, '경판'), (149, '필사본')]); EV_GROUPS = sorted({g for _, g in PP_WORKS})
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
PP_PAGES = globals().get('PP_PAGES', 16); PP_SHOW = globals().get('PP_SHOW', 3)
GE = EA['G']
OUTD = ROOT + '/기록/판독_면진단'; os.makedirs(OUTD, exist_ok=True)
try:
    from IPython.display import display
except Exception:
    display = print

def read_lines(crops, AB):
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
    return keep, {'보정 없음': [txt[k] for k in keep], '보정': [GE['beam'](out[k][2], *AB) for k in keep], '확신도': [conf[k] for k in keep]}

def a2r_map(A, ref):
    """판독 글자 위치 → 정답 글자 위치(맞춘 결과)"""
    m = [0] * len(A)
    for op in Lv.opcodes(A, ref):
        for x in range(op.src_start, op.src_end):
            m[x] = min(op.dest_start + (x - op.src_start), max(op.dest_start, op.dest_end - 1)) if op.tag in ('equal', 'replace') else op.dest_start
    return m

def montage(crops, keep, bad):
    """판독 모델이 본 행 그림을 오른쪽부터 이어 붙임. 오류가 많은 행은 붉은 테두리, 위에 행 번호"""
    cs = [crops[k].convert('RGB') for k in keep]
    H = max(c.size[1] for c in cs); sc = min(1.0, 900 / H); cs = [c.resize((max(1, round(c.size[0] * sc)), max(1, round(c.size[1] * sc)))) for c in cs]
    W = sum(c.size[0] + 6 for c in cs) + 6; M = Image.new('RGB', (W, round(H * sc) + 30), 'white'); d = ImageDraw.Draw(M); x = W - 6
    for i, c in enumerate(cs):
        x -= c.size[0]; M.paste(c, (x, 26))
        if i in bad: d.rectangle([x - 2, 24, x + c.size[0] + 1, 26 + c.size[1] + 1], outline=(220, 0, 0), width=3)
        d.text((x + 2, 4), str(i + 1), fill=(220, 0, 0) if i in bad else (0, 0, 0)); x -= 6
    return M

ALL = {}
for n, grp in PP_WORKS:
    AB = SITE_AB.get(grp, (0.3, 1.0)); pilsa = grp == '필사본'
    work = find_work(n)
    if not work: print(n, '폴더를 못 찾음'); continue
    name = nfc(os.path.basename(work)); print(f'\n######## [{grp}] {name}  (보정 {AB})', flush=True)
    GT = toks(EA['read_gt'](gt_files(work))); vocab = {}; Gi = np.array([vocab.setdefault(x, len(vocab)) for x in GT], np.int64)
    P = EA['pages'](work); inner = P[1:-1] if len(P) > 4 else P
    pick = sorted({round(i * (len(inner) - 1) / max(1, PP_PAGES - 1)) for i in range(PP_PAGES)}) if len(inner) > PP_PAGES else range(len(inner))
    if globals().get('PP_FACES'):   # PP_FACES=['0002_004a']처럼 면 이름 일부를 주면 그 면만 본다(그 면들은 다 '나쁜 면'으로 찍음)
        pick = [i for i in range(len(inner)) if any(k in inner[i][0] for k in PP_FACES)]; PP_SHOW = max(PP_SHOW, len(pick) * 2)
    FACES = []; LN = []   # LN: (행 길이, 확신도, 오류 수)
    for i in pick:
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
            if len(crops) < 6: print(f'  {fname}: 행 {len(crops)}개만 찾음, 건너뜀'); continue
            keep, R = read_lines(crops, AB)
            LT = {v: [toks(x) for x in R[v]] for v in ('보정 없음', '보정')}; A = [t for l in LT['보정'] for t in l]
            if len(A) < 20: print(f'  {fname}: 읽은 글자 {len(A)}개, 건너뜀'); continue
            s_, e_, d_ = locate([vocab.get(x, -1) for x in A], Gi); ref = GT[s_:e_]
            row = [k for k, l in enumerate(LT['보정']) for _ in l]
            er = {v: Lv.distance([t for l in LT[v] for t in l], ref) for v in LT}
            F = {'면': fname, '행': len(keep), '잡행으로 뺀 행': len(crops) - len(keep), '정답 글자': len(ref),
                 '보정 없음': round(100 * er['보정 없음'] / max(1, len(ref)), 2), '보정': round(100 * er['보정'] / max(1, len(ref)), 2),
                 '평균 확신도': round(float(np.mean(R['확신도'])), 3), '정답에 없음': d_ / max(1, len(ref)) > 0.4}
            # 행마다 오류 수와 그 행에 맞는 정답 조각
            m = a2r_map(A, ref); lines = []; off = 0
            mw = float(np.median([crops[q].size[0] for q in keep])) or 1.0   # 행 폭 비(좁은 잔글씨 행 찾기용)
            for k, l in enumerate(LT['보정']):
                if not l: lines.append({'판독': '', '정답': '', '오류': 0, '확신도': R['확신도'][k]}); continue
                r0, r1 = m[off], m[off + len(l) - 1] + 1; seg = ref[r0:r1]; e = Lv.distance(l, seg)
                lines.append({'판독': ''.join(l), '보정 없음': R['보정 없음'][k], '정답': ''.join(seg), '오류': e, '확신도': round(R['확신도'][k], 3), '길이': len(l),
                              '폭비': round(crops[keep[k]].size[0] / mw, 2), '높이비': round(crops[keep[k]].size[1] / max(c.size[1] for c in crops), 2)})
                if not F['정답에 없음']: LN.append((len(l), R['확신도'][k], e))
                off += len(l)
            F['행별'] = lines; F['_im'] = im; F['_crops'] = crops; F['_keep'] = keep
            FACES.append(F)
            print(f"  {fname}: 행 {F['행']}(잡행 {F['잡행으로 뺀 행']}), 정답 {F['정답 글자']}자, 보정 없음 {F['보정 없음']}%, 보정 {F['보정']}%, 확신도 {F['평균 확신도']}" + ('  ← 정답에 맞춰지지 않음' if F['정답에 없음'] else ''), flush=True)
    ok = [f for f in FACES if not f['정답에 없음']]
    if not ok: continue
    tot = sum(f['정답 글자'] for f in ok); print(f'\n  작품 전체: 면 {len(ok)}/{len(FACES)}, 정답 {tot}자, 보정 없음 {sum(f["보정 없음"] * f["정답 글자"] for f in ok) / tot:.2f}%, 보정 {sum(f["보정"] * f["정답 글자"] for f in ok) / tot:.2f}%')
    errs = sorted(e for *_, e in LN); E = sum(errs)
    if E:
        top = sum(sorted(errs, reverse=True)[:max(1, len(errs) // 10)])
        print(f'  오류가 가장 많은 행 10%에 몰린 오류: {100 * top / E:.0f}%  (행 {len(errs)}개, 오류 {E})')
        for lo, hi in ((0, .7), (.7, .8), (.8, .9), (.9, 1.01)):
            sel = [(L, e) for L, c, e in LN if lo <= c < hi]
            if sel: print(f'    확신도 {lo:.1f}~{min(hi, 1):.1f}: 행 {len(sel)}, 글자당 오류 {100 * sum(e for _, e in sel) / max(1, sum(L for L, _ in sel)):.1f}%')
    for F in sorted(ok, key=lambda f: -f['보정'])[:PP_SHOW]:
        print(f"\n  ==== 나쁜 면 {F['면']}  보정 {F['보정']}% (보정 없음 {F['보정 없음']}%)")
        for k, L_ in enumerate(F['행별']):
            mk = '!!' if L_['오류'] >= 3 else '  '
            print(f"   {mk}{k + 1:>2} 오류 {L_['오류']:>2} 확신도 {L_['확신도']}\n       판독 {L_['판독']}\n       정답 {L_['정답']}")
        bad = {k for k, L_ in enumerate(F['행별']) if L_['오류'] >= 3}
        Mt = montage(F['_crops'], F['_keep'], bad); im = F['_im'].convert('RGB'); im.thumbnail((900, 900))
        stem = re.sub(r'[^0-9A-Za-z가-힣]+', '_', f"{n}_{F['면']}")
        Mt.save(f'{OUTD}/{stem}_행.png'); im.save(f'{OUTD}/{stem}_면.jpg', quality=85)
        print('   (위: 면 전체, 아래: 판독 모델이 본 행. 붉은 테두리는 오류 3개 이상인 행)'); display(im); display(Mt)
    ALL[name] = [{k: v for k, v in f.items() if not k.startswith('_')} for f in FACES]
fn = ROOT + f"/기록/판독_면진단_{EV_A}_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump(ALL, open(fn, 'w'), ensure_ascii=False, indent=1); print('\n저장', fn)
