# 필사본 학습 곡선 시험(Colab, GPU). 필사본 학습 자료를 늘리면 필사본 오류율이 얼마나 더 떨어질지 가늠한다. 사이트 모델은 건드리지 않는다.
# 쓰는 법(셀): LC_FRACS=[0.25, 0.5, 1.0]; LC_EP=3; exec(requests.get(RAW + 'training/probes/learning_curve_pilsa.py').text)
# 하는 일
#   1) train_svtrv2_pilsa.py와 똑같이 자료를 부르고 거른다(검증 작품·시험용 책·언간 빼기, 정답 점검 통과 행만).
#   2) AI허브 필사본 행을 '책' 단위로 섞어(씨앗 고정) 앞에서부터 25%·50%·100%의 책만 쓴다. 작은 묶음은 큰 묶음에 들어 있다.
#      그 밖의 자료(경판, 원문+정답 작품 행, AI허브 목판본)는 모두 똑같이 넣는다. LC_BOOKS=True면 원문+정답 작품도 같은 몫만 쓴다.
#   3) 매번 같은 출발점(svtrv2_model_v2: 필사본 전체를 배우기 전 모델)에서, 같은 걸음 수(에폭마다 필사본 LC_NPS행, LC_EP에폭)로 배운다.
#      그래서 차이는 '본 필사본의 가짓수(책·필사자)'에서만 난다. 결과 모델은 1_모델/svtrv2_model_lc25.pt 등(사이트와 무관).
#   4) eval_set.py로 검증 필사본 6종을 보정 없이 채점한다(면·구간 고르기는 지금 사이트 모델 p7로 고정해 세 모델이 같은 면을 읽게 한다).
#   중간에 끊기면 같은 셀을 다시 돌린다. 끝난 몫은 건너뛰고, 하던 몫은 에폭 단위로 이어서 배운다.
# 결과: '기록/학습곡선_필사본.json' (몫마다 책 수·행 수·검증 필사본 오류율, 작품별 오류율)
import os, json, math, random, requests, gc
RAW = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/'
LC_FRACS = globals().get('LC_FRACS', [0.25, 0.5, 1.0]); LC_EP = globals().get('LC_EP', 3); LC_NPS = globals().get('LC_NPS', 60000)
LC_BOOKS = globals().get('LC_BOOKS', False); LC_NAH = globals().get('LC_NAH', 25000); LC_NKP = globals().get('LC_NKP', 10**9); LC_REP_BOOK = globals().get('LC_REP_BOOK', 3)
#   빨리 돌리려면(그래픽 카드가 느릴 때): LC_NAH(AI허브 목판본 행), LC_NKP(경판 행), LC_REP_BOOK(원문+정답 작품 되풀이)을 줄인다. 세 몫에 똑같이 적용된다.
LC_REF = globals().get('LC_REF', 'p7')
ROOT = '/content/drive/MyDrive/방각본_판독기'; OUTF = ROOT + '/기록/학습곡선_필사본.json'
RES = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
tag_of = lambda f: f'lc{int(round(f * 100))}'
todo_train = [f for f in LC_FRACS if not os.path.exists(ROOT + f'/1_모델/svtrv2_model_{tag_of(f)}.pt') or RES.get(tag_of(f), {}).get('학습') != '끝']

if todo_train:
    # ---- 1) 자료: train_svtrv2_pilsa.py의 앞부분(학습 직전까지)을 그대로 돈다. 출발 모델은 v2 ----
    SV_FROM = 'v2'; SV_ADD = False; SV_TAG = 'lc'
    _p = requests.get(RAW + 'train_svtrv2_pilsa.py', timeout=60).text
    exec(_p[:_p.index('\n# ---------------- 4) 학습')], globals())
    _loop = _p[_p.index('\n# ---------------- 4) 학습'):_p.index('\n# ---------------- 5) 시험')]
    _loop = _loop.replace('NPS = min(len(PALL), 60000)', 'NPS = LC_NPS').replace('EP = SV_EP;', 'EP = LC_EP;')
    _loop = _loop.replace('NAH = min(len(AHtr), 25000)', 'NAH = min(len(AHtr), LC_NAH)').replace('NKP = len(KTR)', 'NKP = min(len(KTR), LC_NKP)')
    REP_BOOK = LC_REP_BOOK
    assert 'NPS = LC_NPS' in _loop and 'EP = LC_EP;' in _loop, '학습 코드 모양이 바뀌었어요. 이 스크립트를 고쳐야 해요.'
    INIT_STATE = torch.load(SV_INIT, map_location='cpu', weights_only=False)['state']
    PB = [(ALL[i][0], ALL[i][1], ALL[i][2]) for i in sorted(keep) if i not in EXV]   # PALL과 같은 행, 책 이름을 붙여서
    books_ = sorted({b for _, _, b in PB}); random.Random(0).shuffle(books_)
    BKB_ALL = dict(BKB); bk_ = sorted(BKB_ALL); random.Random(0).shuffle(bk_)
    print(f'AI허브 필사본(거른 뒤) {len(PB)}행, {len(books_)}책 / 원문+정답 작품 {len(bk_)}개', flush=True)
    for f in todo_train:
        tag = tag_of(f); use = set(books_[:max(1, round(len(books_) * f))])
        PALL = [(p, t) for p, t, b in PB if b in use]; npl = len(PALL)
        if len(PALL) < LC_NPS: PALL = PALL * math.ceil(LC_NPS / len(PALL))   # 책이 적으면 같은 행을 되풀이해 걸음 수를 맞춘다
        if LC_BOOKS:
            BKB = {k: BKB_ALL[k] for k in bk_[:max(1, round(len(bk_) * f))]}; NBK = sum(min(len(v), BOOK_CAP) for v in BKB.values())
        print(f'\n===== {tag}: 필사본 {len(use)}책 {npl}행' + (f', 원문+정답 작품 {len(BKB)}개' if LC_BOOKS else '') + ' =====', flush=True)
        svm.load_state_dict(INIT_STATE); svm.train(); random.seed(1); torch.manual_seed(1)
        SV_TAG = tag; t0_ = time.time()
        exec(_loop, globals())
        RES[tag] = {'몫': f, '책 수': len(use), '행 수': npl, '에폭': LC_EP, '에폭마다 필사본 행': LC_NPS, '원문+정답 작품 수': len(BKB),
                    '학습 중 검증(AI허브 시험 필사본, 보정 없음)': [[e, round(q * 100, 2)] for e, _, _, q in logs], '걸린 분': round((time.time() - t0_) / 60), '학습': '끝'}
        json.dump(RES, open(OUTF, 'w'), ensure_ascii=False, indent=1)
        ck = ROOT + f'/1_모델/ckpt_svtrv2_{tag}.pt'
        if os.path.exists(ck): os.remove(ck)   # 이어 배우기용 중간 파일(크다). 결과 모델은 남긴다
    del svm; gc.collect(); torch.cuda.empty_cache()

# ---- 4) 검증 필사본으로 채점: 기준 모델(p7)이 고른 면을 세 모델이 똑같이 읽는다 ----
for f in LC_FRACS:
    tag = tag_of(f)
    if '검증 필사본' in RES.get(tag, {}): continue
    E = {'EV_A': LC_REF, 'EV_B': tag, 'EV_LM': False, 'EV_GROUPS': ['필사본']}
    exec(requests.get(RAW + 'eval_set.py', timeout=60).text, E)
    s = E['SUM'].get('필사본', {})
    RES[tag]['검증 필사본'] = s.get(tag); RES[tag]['같은 면 기준 모델(' + LC_REF + ')'] = s.get(LC_REF)
    RES[tag]['작품별'] = {r['작품'][:20]: [r[LC_REF], r[tag]] for r in E['R']}
    json.dump(RES, open(OUTF, 'w'), ensure_ascii=False, indent=1)
    del E; gc.collect()
    try: import torch; torch.cuda.empty_cache()
    except Exception: pass

print('\n[필사본 학습 곡선] 같은 출발점(v2)·같은 걸음 수, 보정 없음. 검증 필사본 6종 글자 오류율(글자 가중)')
for f in LC_FRACS:
    r = RES.get(tag_of(f), {})
    v = r.get('검증 필사본') or {}
    print(f"  {tag_of(f):6s} 책 {r.get('책 수')}  행 {r.get('행 수')}  →  {v.get('글자 가중')}%  (작품 평균 {v.get('작품 평균')}%)")
ref = (RES.get(tag_of(LC_FRACS[-1]), {}).get('같은 면 기준 모델(' + LC_REF + ')') or {})
print(f"  참고: 지금 사이트 모델 {LC_REF} {ref.get('글자 가중')}% (더 오래, 원문+정답 작품도 더 배운 모델)")
print('저장', OUTF)
