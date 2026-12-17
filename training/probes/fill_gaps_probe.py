# 필사본 행 메우기(fill_gaps, 판독기 KP.fillGaps) 켬/끔 비교(Colab, 학습 없음).
# 쓰는 법(셀): FG_A='p11'; EV_LMFILE=ROOT+'/4_말뭉치_비공개/lm7_pilsa_eval_1215.gz'; exec(requests.get(RAW + 'training/probes/fill_gaps_probe.py').text)
# 검증 필사본마다 eval_set과 같은 면(EV_PAGES, 기본 11)을 같은 모델로 두 번 읽는다: 행 메우기 끔 → 켬.
# 보는 것: 작품별 글자 오류율(보정 끔/켬), 채점한 정답 글자 수(놓친 행을 메우면 늘어난다), 더한 행 수.
# 결과는 '기록/행메우기_시험_<모델>_<시각>.json'. 정답 문장은 남기지 않는다.
import datetime, requests
EV_A = globals().get('FG_A', 'p11'); EV_B = EV_A; EV_LM = True; EV_AB = []; EV_GROUPS = ['필사본']
EV_PAGES = globals().get('FG_PAGES', 11)
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
CNT = {'더한 행': 0}
_fg = B['fill_gaps']
def _fg_count(bs, g):
    r = _fg(bs, g); CNT['더한 행'] += len(r) - len(bs); return r
B['fill_gaps'] = _fg_count
K0, K1 = EV_A, EV_A + '+LM'
W = []
for n in WORKS['필사본']:
    out = {}
    for on in (False, True):
        B['FILL_GAPS'] = on; CNT['더한 행'] = 0
        r = eval_work(n, '필사본')
        if not r: break
        out[on] = {'보정 끔': r[K0], '보정 켬': r[K1], '정답 글자': r['정답 글자'], '채점 면': r['채점 면'], '더한 행': CNT['더한 행']}
    if len(out) == 2:
        row = {'작품': r['작품'], '끔': out[False], '켬': out[True]}; W.append(row)
        print(f"  → {r['작품'][:20]}: 보정 켬 {out[False]['보정 켬']:.2f} → {out[True]['보정 켬']:.2f}%, 정답 글자 {out[False]['정답 글자']} → {out[True]['정답 글자']}, 더한 행 {out[True]['더한 행']}", flush=True)
def tot(on, k):
    n = sum(w[on]['정답 글자'] for w in W); return round(sum(w[on][k] * w[on]['정답 글자'] for w in W) / max(1, n), 2), n
print(f'\n===== 필사본 {len(W)}종, 작품마다 면 {EV_PAGES}개, 모델 {EV_A}')
for on, lab in (('끔', '행 메우기 끔'), ('켬', '행 메우기 켬')):
    a, n = tot(on, '보정 끔'); b, _ = tot(on, '보정 켬')
    print(f'  {lab}: 보정 끔 {a:.2f}%  보정 켬 {b:.2f}%  채점 정답 {n}자  더한 행 {sum(w[on]["더한 행"] for w in W)}')
print(f"  보정 켬 기준 나아진 작품 {sum(w['켬']['보정 켬'] < w['끔']['보정 켬'] for w in W)} / 나빠진 작품 {sum(w['켬']['보정 켬'] > w['끔']['보정 켬'] for w in W)}")
os.makedirs(ROOT + '/기록', exist_ok=True)
fn = ROOT + f"/기록/행메우기_시험_{EV_A}_{datetime.datetime.now().strftime('%Y-%m-%d_%H%M')}.json"
json.dump({'모델': EV_A, '면': EV_PAGES, '작품': W}, open(fn, 'w'), ensure_ascii=False, indent=1)
print('저장', fn)
