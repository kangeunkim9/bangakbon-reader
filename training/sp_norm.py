# 띄어쓰기 학습·시험 자료를 판독기 기준(2026-12-07 저장소 주인이 정함)으로 맞춘다
# 1 조사는 붙인다  2 '왈'은 띄운다  3 의존 명사는 붙인다  4 'ᄒᆞ다'는 앞말에 붙인다  5 인물 이름과 호칭은 붙인다(이부인)
SP_DIR = globals().get('SP_DIR', './')
import gzip, re, unicodedata, collections, sys, json
n = lambda s: unicodedata.normalize('NFC', s)
CL = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]*[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
syl = lambda w: CL.findall(w)
S = lambda s: [n(x) for x in s.split()]
PART = set(S('의 을 를 ᄅᆞᆯ ᄋᆞᆯ 과 에 은 는 ᄂᆞᆫ ᄋᆞᆫ 으로 ᄋᆞ로 ᄭᅴ ᄭᅴ셔 의게 에셔 의셔'))
PART_N = set(S('이 가 도 와 로 ᄃᆞ려 이며 이오 이라 이니'))                     # 홀로도 쓰는 말(이=이것, 가=가다 등)이라 앞말이 이름씨일 때만
ATT = S('의 을 를 ᄅᆞᆯ ᄋᆞᆯ 이 은 ᄂᆞᆫ 과 로 ᄋᆞ로')
DEP = S('즉 바 줄 쥴 듯 것 거 ᄯᆞᄅᆞᆷ ᄲᅮᆫ 뿐 슈 수 리 톄 쳬 양')
DEP_TAIL = set([''] + S('이 을 ᄋᆞᆯ 를 ᄅᆞᆯ 의 은 ᄂᆞᆫ 도 ᄒᆞ ᄒᆞ니 ᄒᆞ고 ᄒᆞ여 ᄒᆞ더라 ᄒᆞᆫ 니 라 이라 이니 업 업ᄉᆞ 업ᄂᆞ 업고 업더라 업다 잇 잇ᄂᆞ 잇고 시 ᄉᆞᆯ ᄉᆞᆫ ᄉᆞᆯ ᄉᆡ 시라 시니'))
TITLE = S('부인 ᄐᆡ부인 태부인 승상 승샹 샹셔 상셔 쇼져 소져 공ᄌᆞ 태ᄌᆞ ᄐᆡᄌᆞ 원슈 원쉬 부마 공쥬 한림 시랑 태부 ᄐᆡ부 각노 각로 태ᄉᆞ ᄐᆡᄉᆞ 낭군 노야 노얘 샹공 상공 쳐ᄉᆞ 학ᄉᆞ ᄒᆞᆨᄉᆞ 어ᄉᆞ 시어ᄉᆞ 도독 장군 쟝군 공 씨')
STOP = set(S('그 뎌 져 두 세 네 모든 여러 졔 그ᄃᆡ 엇던 이런 그런 뎌런 우리 너 나 내 네 ᄒᆞᆫ 일 엇지 다 ᄯᅩ 각 본 쳔 만 ᄇᆡᆨ 왈 즉'))
HAJ = lambda w: w.startswith(n('ᄒᆞ')) and not re.match(n('ᄒᆞᆫ|ᄒᆞᄂᆞᆯ|ᄒᆞ로|ᄒᆞ나|ᄒᆞᆫ가지|ᄒᆞᆫ번'), w)
FIN_NL = re.compile(n('[ᆫᆯ]$'))
VERBEND = re.compile(n('(다|라|오|고|니|며|여|셔|치|시|게|지|디|야|뇨|리|면|아|어|히|이)$'))
C = None
def nouns(lines):
    global C
    C = collections.Counter(w for l in lines for w in l.split())
    cnt = collections.Counter()
    for w, k in C.items():
        for a in S('을 를 ᄋᆞᆯ ᄅᆞᆯ 의'):
            if w.endswith(a) and len(syl(w)) > len(syl(a)): cnt[w[:-len(a)]] += k
    return {p for p, k in cnt.items() if k >= 3 and not VERBEND.search(p)}
PREF = None
def attested(prefix, k=3):
    global PREF
    if PREF is None:
        PREF = collections.Counter()
        for w, c in C.items():
            g = syl(w)
            for i in range(2, len(g) + 1): PREF[''.join(g[:i])] += c
    return PREF[prefix] >= k
def norm_line(l, N, cnt, ex):
    ws = n(l).split(); out = []
    for w in ws:
        # 2 왈 띄움
        if w.endswith('왈') and len(syl(w)) >= 2 and w != '왈':
            out.append(w[:-1]); out.append('왈'); cnt['왈 띄움'] += 1; ex['왈 띄움'].append(w); continue
        p = out[-1] if out else None
        def merge(k):
            cnt[k] += 1
            if len(ex[k]) < 12: ex[k].append(p + ' ' + w)
            out[-1] = p + w
        if p is not None and p != '왈':
            if w in PART: merge('조사 붙임'); continue
            if w in PART_N and not p.endswith('의') and (p in TITLE or (p in N and C[p + w] >= 5 and w not in ('가', '와'))): merge('조사 붙임'); continue
            d = next((d for d in DEP if w.startswith(d) and w[len(d):] in DEP_TAIL), None)
            if d and FIN_NL.search(syl(p)[-1]): merge('의존 명사 붙임'); continue
            if HAJ(w) and p in N and C[p + w] >= 2 and not re.search(n('(져|려|거|나|케|노|듯|ᄐᆞᆺ|이)$'), p) and len(syl(p)) >= 2 and attested(p + syl(w)[0]): merge('ᄒᆞ다 붙임'); continue
            t = next((t for t in TITLE if w.startswith(t) and (w == t or w[len(t):] in DEP_TAIL or w[len(t):] in set(ATT) | PART)), None)
            if t and 1 <= len(syl(p)) <= 3 and p not in STOP and not VERBEND.search(p) and not any(p.endswith(a) for a in ATT) and attested(p + t, 2):
                merge('이름+호칭 붙임'); continue
        out.append(w)
    return ' '.join(out)
if __name__ == '__main__':
    tr = gzip.open(SP_DIR + 'sp_train3.txt.gz', 'rt').read().split('\n')
    N = nouns(tr)
    for src, dst in [(SP_DIR + a, SP_DIR + b) for a, b in [('sp_train3.txt.gz', 'sp_train4.txt.gz'), ('sp_test.txt.gz', 'sp_test4.txt.gz'), ('sp_test_kohico.txt.gz', 'sp_test_kohico4.txt.gz')]]:
        cnt = collections.Counter(); ex = collections.defaultdict(list)
        L = gzip.open(src, 'rt').read().split('\n'); out = [norm_line(l, N, cnt, ex) for l in L]
        gzip.open(dst, 'wt').write('\n'.join(out))
        print(src, dict(cnt))
        if 'test' in src:
            for k, v in ex.items(): print('  ', k, ' / '.join(v[:12]))
