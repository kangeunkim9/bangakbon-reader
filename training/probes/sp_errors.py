# 사이트 띄어쓰기 모델(spacer3) 오류를 종류별로 센다
import gzip, re, json, collections, unicodedata, sys
import numpy as np, torch, torch.nn as nn
src = open(__import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'train_spacer.py')).read()
exec(src[:src.index("tr = [prep(l)")])                      # prep, CL 등
exec(src[src.index("class Spacer"):src.index("m = Spacer(len(V))")])
ck = torch.load(globals().get('SP_MODEL', 'spacer3.pt'), weights_only=False); V = ck['vocab']; idx = {g: i for i, g in enumerate(V)}
m = Spacer(len(V)); m.load_state_dict(ck['state']); m.eval()
nfc = lambda s: unicodedata.normalize('NFC', s)
SET = lambda s: set(nfc(x) for x in s.split())
FORMULA = SET('각셜 ᄎᆞ셜 차셜 화셜 각설 차설 화설 이ᄯᆡ 이ᄯᆡ의 이윽고 일일은 추셜 셜 왈 문왈 답왈 고왈 쇼왈 탄왈 ᄃᆡ왈 소왈 ᄒᆞ더라 ᄒᆞ니라 ᄒᆞ엿더라 ᄒᆞ거ᄂᆞᆯ ᄒᆞᆫᄃᆡ 이러구러 잇ᄯᆡ 슈일 후 ᄒᆞ로ᄂᆞᆫ')
DEP = SET('못 아니 바 바ᄅᆞᆯ 바로 것 거시 거ᄉᆞᆯ 줄 쥴 듯 듯ᄒᆞ니 ᄯᆞᄅᆞᆷ ᄲᅮᆫ 뿐 슈 수 즉 ᄎᆞ ᄯᆡ ᄯᆡ의 동안 양 톄 쳬 만 지 디 것과 리 니 이')
AUX0 = tuple(nfc(x) for x in 'ᄇᆞ리 보 주 두 디 지 잇 계시 노 가 오 나'.split())
PART = SET('과 와 의 을 를 ᄅᆞᆯ 이 가 은 는 ᄂᆞᆫ 로 으로 ᄋᆞ로 도 ᄭᅴ 의게 게 셔 에 이라 이니')
TITLE = SET('승상 샹셔 상셔 부인 쇼져 소져 공ᄌᆞ 태ᄌᆞ ᄐᆡᄌᆞ 원슈 원쉬 부마 공쥬 한림 시랑 태부 ᄐᆡ부 각노 각로 태ᄉᆞ ᄐᆡᄉᆞ 낭군 부친 모친 태부인 ᄐᆡ부인 노얘 노야 샹공 상공')
def cat(L, R):
    l, r = ''.join(L), ''.join(R)
    if l in FORMULA or r in FORMULA or r.startswith('왈') or l.endswith('왈') or r.startswith(nfc('ᄒᆞ더')) or r.startswith(nfc('ᄒᆞ니라')): return '상투어(각설·왈·ᄒᆞ더라 등)'
    if r in TITLE or l in TITLE or any(r.startswith(t) for t in TITLE if len(t) > 1) or any(l.endswith(t) for t in TITLE if len(t) > 1): return '호칭·관직 붙음/띄움'
    if r in PART: return '조사를 띄움/붙임'
    if r.startswith(nfc('ᄒᆞ')) or r.startswith(nfc('ᄒᆡ')) or r.startswith('되'): return 'ᄒᆞ다·되다 붙음(한자어+ᄒᆞ)'
    if r in DEP or R[0] in DEP: return '의존명사·부정어(못·아니·바·줄·듯)'
    if r.startswith(AUX0): return '보조 용언(ᄇᆞ리다·보다·주다·잇다 등)'
    if len(L) >= 2 and len(R) >= 2 and len(L) + len(R) == 4: return '두 글자+두 글자(한자어·성어)'
    return '그 밖의 낱말 사이'
def run(fn, name):
    lines = [prep(l) for l in gzip.open(fn, 'rt').read().split('\n') if l.strip()]
    X = np.array([idx.get(g, 1) for t, _ in lines for g in t], np.int64); Y = np.array([y for _, l in lines for y in l])
    G = [g for t, _ in lines for g in t]
    with torch.no_grad(): P = np.concatenate([torch.sigmoid(m(torch.from_numpy(X[None, i:i + 4096]))).numpy()[0] for i in range(0, len(X), 4096)]) > 0.5
    # 줄 끝은 언제나 띄움이라 빼고 센다
    ends = set(np.cumsum([len(t) for t, _ in lines]) - 1)
    # 정답 낱말 경계
    st = [0]; [st.append(i + 1) for i in range(len(Y)) if Y[i]]
    wid = np.zeros(len(Y), int); w = 0
    for i in range(len(Y)): wid[i] = w; w += int(Y[i])
    words = collections.defaultdict(list); [words[wid[i]].append(G[i]) for i in range(len(G))]
    miss = collections.Counter(); extra = collections.Counter(); ex = collections.defaultdict(list); n = 0; nsp = 0
    pair = collections.Counter()
    for i in range(len(Y)):
        if i in ends: continue
        n += 1; nsp += Y[i]
        if Y[i] and not P[i]:
            L, R = words[wid[i]], words[wid[i] + 1]; c = cat(L, R); miss[c] += 1; pair[('붙임', ''.join(L[-2:]) + '|' + ''.join(R[:2]))] += 1
            if len(ex[('붙임', c)]) < 3: ex[('붙임', c)].append(''.join(L) + ' ' + ''.join(R) + '  →  ' + ''.join(L) + ''.join(R))
        elif P[i] and not Y[i]:
            W = words[wid[i]]; k = i - (st[wid[i]] if wid[i] < len(st) else 0); L, R = W[:k + 1], W[k + 1:]; c = cat(L, R); extra[c] += 1; pair[('띄움', ''.join(L[-2:]) + '|' + ''.join(R[:2]))] += 1
            if len(ex[('띄움', c)]) < 3: ex[('띄움', c)].append(''.join(W) + '  →  ' + ''.join(L) + ' ' + ''.join(R))
    tp = int((P & (Y > 0)).sum()); pp = int(P.sum()); yy = int(Y.sum())
    print(f'\n===== {name}: 글자 {len(G)}, 글자 사이 {n}곳(띄움 {nsp}곳)  정밀도 {tp/pp*100:.1f}% 재현율 {tp/yy*100:.1f}% F1 {2*tp/(pp+yy)*100:.1f}%')
    print(f'  틀린 곳 {sum(miss.values())+sum(extra.values())}: 띄워야 할 곳을 붙임 {sum(miss.values())}, 붙여야 할 곳을 띄움 {sum(extra.values())}')
    cats = sorted(set(miss) | set(extra), key=lambda c: -(miss[c] + extra[c]))
    for c in cats:
        print(f'  {c:28s} 붙임 {miss[c]:4d}  띄움 {extra[c]:4d}')
        for kind in ('붙임', '띄움'):
            for e in ex[(kind, c)][:2]: print(f'      [{kind}] {e}')
    print('  자주 틀리는 자리(앞 두 글자|뒤 두 글자):', ', '.join(f'{k}:{v}({c})' for (k, v), c in pair.most_common(25)))
    return {'F1': round(2*tp/(pp+yy)*100, 1), '붙임': dict(miss), '띄움': dict(extra)}
R = {'장서각(뉴시삼대록 권5)': run('sp_test.txt.gz', '장서각 시험(뉴시삼대록 권5)'), '금향정기(KOHICO)': run('sp_test_kohico.txt.gz', '금향 시험(KOHICO)')}
json.dump(R, open('err_sp.json', 'w'), ensure_ascii=False, indent=1)
