# LLM에게 처음부터 한자 병기를 시키면 사전 방식보다 나은지 재기(Colab, GPU 필요 없음)
# 쓰는 법(셀):
#   LH_N=0; exec(requests.get(RAW + 'training/probes/llm_hanja_probe.py').text)     # 0이면 시험 면 전부, 숫자면 그만큼 조각만(빨리 보기)
#   LH_HOLD='auto'(또는 ['작품', ...]): 유이양문록 대신 학습 자료의 다른 작품을 사전·예에서 빼고 그 작품으로 잰다
# 키: Colab 보안 비밀에 DEEPSEEK_KEY, ANTHROPIC_KEY, GEMINI_KEY 가운데 있는 것만 잰다. 코드·저장소에 키를 넣지 않는다.
#   모델 이름 바꾸기: LH_DEEPSEEK(기본 deepseek-chat), LH_CLAUDE(기본 claude-sonnet-5-5), LH_GEMINI(기본 gemini-3.6-flash, 사이트 기본과 같음)
# 시험: 드라이브 4_말뭉치_비공개/byt5_hanja/hanja_test.jsonl.gz(유이양문록 권11, 학습·사전에 안 씀). ByT5·사전 방식과 같은 면, 같은 채점.
# 하는 일
#   1) 한자를 뺀 본문을 700자쯤씩 잘라 LLM에 넣고 "장서각 입력자처럼 필요한 곳에만 표기(漢字)로 병기"하게 한다.
#      같은 책의 다른 권(학습 자료)에서 고른 병기 예 2개를 함께 보낸다.
#   2) 답에서 괄호를 걷어 원문과 맞춰, 병기한 자리를 음절마다 되찾는다(원문 글자를 바꾼 답은 그 조각만 버림).
#   3) 채점(사전 방식과 같은 기준): 'LLM만'(단 것은 모두 자동), 'LLM+사전 검사'(사전에 있는 표기·한자 짝이면 자동, 아니면 확인 필요)
# 결과: '기록/llm_hanja_<시각>.json'. 답은 '기록/llm_hanja_cache_<모델>.json'에 모아 두어 끊겨도 이어서 한다.
# 본문 조각이 DeepSeek·Anthropic 서버로 간다(장서각 공개 전사문). 이용자 화면 기능과 같은 조건.
import os, re, json, gzip, random, time, datetime, unicodedata, collections, difflib, requests, concurrent.futures as cf
from google.colab import userdata
ROOT = globals().get('LH_ROOT', '/content/drive/MyDrive/방각본_판독기'); DATA = ROOT + '/4_말뭉치_비공개/byt5_hanja'; LOGD = ROOT + '/기록'
RAWT = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/'
LH_N = globals().get('LH_N', 0); LH_W = globals().get('LH_W', 8); LH_CH = globals().get('LH_CH', 700)
_s = requests.get(RAWT + 'train_byt5_hanja.py', timeout=60).text
exec(_s[_s.index('# ── 음절 나누기'):_s.index('\ndef decide_comb')], globals())   # units, words_of, build_dict, dict_spans 등(토치 없이)

def load(fn): return [json.loads(l) for l in gzip.open(fn, 'rt', encoding='utf-8')]
TR, TE = load(DATA + '/hanja_train.jsonl.gz'), load(DATA + '/hanja_test.jsonl.gz')
# 다른 작품으로 재기: LH_HOLD=['작품이름', ...] 또는 'auto'(병기가 많은 작품 가운데 둘을 고름).
#   고른 작품은 학습 자료(사전·병기 예)에서 통째로 빼고, 작품마다 앞에서부터 LH_HN조각(700자쯤)만 시험으로 쓴다.
LH_HOLD = globals().get('LH_HOLD'); LH_HN = globals().get('LH_HN', 30)
wn = lambda r: unicodedata.normalize('NFC', r.get('w', ''))
if LH_HOLD:
    ny = collections.Counter(); ns = collections.Counter()
    for r in TR: ny[wn(r)] += len(r['y']); ns[wn(r)] += len(r['t'])
    print('학습 자료 작품(병기 수·글자 수, 많은 것부터):', [(w, ny[w], ns[w]) for w, _ in ny.most_common(25)], flush=True)
    if LH_HOLD == 'auto':
        big = [w for w, n in ny.most_common() if n / max(1, ns[w]) > 0.02 and ns[w] > 60000]
        LH_HOLD = big[1:3] if len(big) >= 3 else big[:2]   # 가장 큰 작품은 사전에 남겨 둔다
    HOLD = [w for w in ny if any(h in w for h in LH_HOLD)]
    TE = [r for r in TR if wn(r) in HOLD]; TR = [r for r in TR if wn(r) not in HOLD]
    print('시험으로 뺀 작품:', HOLD, flush=True)
print('시험 묶음', len(TE), '학습 묶음', len(TR), flush=True)

def metas(rows):
    out = []
    for r in rows:
        us = units(r['t'], r['y'], r['ig'])
        out.append([(c, h, f, sk) for c, is_s, h, f, sk in us])
    return out
TRM = metas(TR); D = build_dict([[(c, None, h, f, sk) for c, h, f, sk in m] for m in TRM])
print('사전(학습 자료로 다시 만든 것): 자동', len(D[0]), '후보', len(D[1]), flush=True)

def render(meta, ann=None):
    """meta를 '표기(漢字)' 꼴 글로. ann이 없으면 정답 병기로"""
    s = []; i = 0
    while i < len(meta):
        c, h, f = meta[i][0], meta[i][1], meta[i][2]
        if ann is None and h and f == 1:
            j = i + 1
            while j < len(meta) and meta[j][1] and meta[j][2] == 0: j += 1
            s.append(''.join(m[0] for m in meta[i:j]) + '(' + ''.join(m[1] for m in meta[i:j]) + ')'); i = j
        else: s.append(c); i += 1
    return ''.join(s)

def cut(meta, n=LH_CH):
    """meta를 n글자쯤에서 띄어쓰기 자리로 자른 조각들"""
    out = []; a = 0
    while a < len(meta):
        b = min(len(meta), a + n)
        if b < len(meta):
            k = b
            while k > a + n // 2 and meta[k][0] != ' ': k -= 1
            if k > a + n // 2: b = k + 1
        out.append(meta[a:b]); a = b
    return out

# 병기 예: 같은 책(유이양문록) 다른 권에서, 병기가 고르게 들어간 조각 2개
random.seed(3)
pool = [ch for r, m in zip(TR, TRM) if '유이양문록' in unicodedata.normalize('NFC', r.get('w', '')) for ch in cut(m, 350)]
pool = [ch for ch in pool if sum(1 for x in ch if x[1] and x[2] == 1) >= 4]
if len(pool) < 2:   # 시험 권과 같은 책이 학습 자료에 없으면(책째로 시험에 뺀 경우) 다른 국문장편에서 고른다
    pool = [ch for m in TRM for ch in cut(m, 350) if sum(1 for x in ch if x[1] and x[2] == 1) >= 6]
SHOTS = random.sample(pool, 2) if len(pool) >= 2 else []
print('병기 예', len(SHOTS), '개', flush=True)

SYS = ('너는 장서각에서 조선 후기 국문장편소설 필사본 전사문에 한자를 병기하는 입력자다.\n'
       '규칙\n'
       '1. 본문 글자는 한 글자도 바꾸거나 더하거나 빼지 않는다. 옛한글 표기(ᄒᆞ, ᄃᆡ, 뎌, 텬 등)도 그대로 둔다.\n'
       '2. 한자어 가운데 병기할 낱말 바로 뒤에 괄호로 한자를 단다. 예: 부인(夫人), 승상(丞相).\n'
       '3. 괄호 안 한자 수는 앞 표기의 음절 수와 같아야 한다. 조사·어미는 괄호 밖에 둔다. 예: 부인(夫人)이\n'
       '4. 장서각 입력자처럼 필요한 곳에만 단다: 인명·관직·지명·뜻이 헷갈릴 수 있는 한자어 위주. 순우리말과 확실하지 않은 말에는 달지 않는다.\n'
       '5. 병기한 본문만 내놓는다. 설명은 쓰지 않는다.')
def messages(meta):
    m = []
    for sh in SHOTS:
        m.append({'role': 'user', 'content': render(sh, ann=False)}); m.append({'role': 'assistant', 'content': render(sh)})
    m.append({'role': 'user', 'content': ''.join(x[0] for x in meta)})
    return m
# render(sh, ann=False)는 정답 없이 본문만 내도록
_render0 = render
def render(meta, ann=None):
    if ann is False: return ''.join(x[0] for x in meta)
    return _render0(meta)

def call_deepseek(msgs):
    key = KEYS['deepseek']
    r = requests.post('https://api.deepseek.com/chat/completions', timeout=180, headers={'Authorization': 'Bearer ' + key},
                      json={'model': globals().get('LH_DEEPSEEK', 'deepseek-chat'), 'messages': [{'role': 'system', 'content': SYS}] + msgs, 'temperature': 0, 'max_tokens': 4000})
    r.raise_for_status(); return r.json()['choices'][0]['message']['content']
def call_claude(msgs):
    key = KEYS['claude']
    r = requests.post('https://api.anthropic.com/v1/messages', timeout=180,
                      headers={'x-api-key': key, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
                      json={'model': globals().get('LH_CLAUDE', 'claude-sonnet-5-5'), 'system': SYS, 'messages': msgs, 'temperature': 0, 'max_tokens': 4000})
    r.raise_for_status(); return ''.join(b.get('text', '') for b in r.json()['content'])
def call_gemini(msgs):
    key = KEYS['gemini']; m = globals().get('LH_GEMINI', 'gemini-3.6-flash')
    r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent', timeout=180,
                      headers={'x-goog-api-key': key, 'content-type': 'application/json'},
                      json={'systemInstruction': {'parts': [{'text': SYS}]},
                            'contents': [{'role': 'model' if x['role'] == 'assistant' else 'user', 'parts': [{'text': x['content']}]} for x in msgs],
                            'generationConfig': {'temperature': 0, 'maxOutputTokens': 4000}})
    r.raise_for_status(); return ''.join(p.get('text', '') for p in r.json()['candidates'][0]['content']['parts'])
KEYS = {}
for nm, sec in (('deepseek', 'DEEPSEEK_KEY'), ('claude', 'ANTHROPIC_KEY'), ('gemini', 'GEMINI_KEY')):
    try:
        v = userdata.get(sec)
        if v: KEYS[nm] = v
    except Exception: pass
MODELS = [(nm, fn) for nm, fn in (('deepseek', call_deepseek), ('claude', call_claude), ('gemini', call_gemini)) if nm in KEYS]
print('잴 모델', [m for m, _ in MODELS], flush=True)
if not MODELS: raise SystemExit('Colab 보안 비밀에 DEEPSEEK_KEY·ANTHROPIC_KEY·GEMINI_KEY 가운데 하나 이상을 넣고 이 노트북에 접근을 허용해 주세요.')

if LH_HOLD:
    TEST, TWORK = [], []
    for w in HOLD:
        chs = [ch for r, m in zip(TE, metas(TE)) if wn(r) == w for ch in cut(m)][:LH_HN]; TEST += chs; TWORK += [w] * len(chs)
else:
    TEST = [ch for m in metas(TE) for ch in cut(m)]; TWORK = ['유이양문록 권11'] * len(TEST)
if LH_N: TEST, TWORK = TEST[:LH_N], TWORK[:LH_N]
print('시험 조각', len(TEST), '글자', sum(len(c) for c in TEST), flush=True)

PAR = re.compile(r'\(([^()]*)\)')
def parse(meta, ans):
    """답에서 병기를 되찾는다: 음절 자리마다 단 한자(없으면 None). 원문과 너무 다르면 None"""
    src = ''.join(x[0] for x in meta)
    ans = unicodedata.normalize('NFC', ans.strip()).replace('（', '(').replace('）', ')')
    plain, anns = [], []   # 괄호 걷은 글, (괄호 직전 글자 위치, 한자)
    for m in re.finditer(r'\(([^()]*)\)|.', ans, re.S):
        if m.group(1) is not None:
            hz = re.sub(r'\s', '', m.group(1))
            if hz and all('㐀' <= ch <= '鿿' or '豈' <= ch <= '﫿' or '\U00020000' <= ch <= '\U0002ffff' for ch in hz): anns.append((len(plain), hz))
            else: plain.extend(m.group(0))
        else: plain.append(m.group(0))
    plain = ''.join(plain); srcn = unicodedata.normalize('NFC', src)
    sm = difflib.SequenceMatcher(None, plain, srcn, autojunk=False)
    if sm.ratio() < 0.97: return None
    # 답 글자 위치 → 원문 글자 위치
    mp = {}
    for a, b, n in sm.get_matching_blocks():
        for t in range(n): mp[a + t] = b + t
    # 원문 글자 위치 → meta 자리(음절 단위; meta 원소는 NFC 음절 하나 또는 글자 하나)
    pos2k = [];
    for k, x in enumerate(meta):
        for _ in unicodedata.normalize('NFC', x[0]): pos2k.append(k)
    out = [None] * len(meta)
    for p, hz in anns:
        if p - 1 not in mp: continue
        kend = pos2k[mp[p - 1]]
        ks = []; k = kend
        while k >= 0 and len(ks) < len(hz) and SYL.fullmatch(meta[k][0]): ks.insert(0, k); k -= 1
        if len(ks) != len(hz): continue
        for n, k in enumerate(ks): out[k] = hz[n]
    return out

def score_st(sts):
    """train_byt5_hanja.py의 채점과 같은 기준"""
    R = collections.Counter(); ex_auto = []; wrong = []; miss = collections.Counter()
    for st in sts:
        i = 0
        while i < len(st):
            if st[i][1] and st[i][2] == 1 and not st[i][3]:
                j = i + 1
                while j < len(st) and st[j][1] and st[j][2] == 0: j += 1
                u = st[i:j]; R['정답병기'] += 1
                form = ''.join(x[0] for x in u); gold = ''.join(x[1] for x in u)
                if all(x[4] == 'auto' for x in u):
                    if all(x[5] == x[1] for x in u): R['자동_맞음'] += 1
                    else: R['자동_틀림'] += 1; wrong.append(f"{form}({gold}→{''.join(x[5] or '?' for x in u)})")
                elif all(x[4] in ('auto', 'cand') for x in u):
                    if all(x[1] in x[6] for x in u): R['후보_안에_정답'] += 1
                    else: R['후보_밖'] += 1
                else: R['못잡음'] += 1; miss[f'{form}({gold})'] += 1
                i = j
            else: i += 1
        i = 0
        while i < len(st):
            if st[i][4] == 'auto':
                j = i + 1
                while j < len(st) and st[j][4] == 'auto' and st[j - 1][0] != ' ': j += 1
                u = st[i:j]; R['자동병기_전체'] += 1
                if not any(x[1] or x[3] for x in u):
                    R['정답에_없는_자리에_자동병기'] += 1; ex_auto.append(''.join(x[0] for x in u) + '(' + ''.join(x[5] for x in u) + ')')
                i = j
            else: i += 1
    return R, ex_auto, wrong, miss

def dict_ok(meta, out):
    """LLM이 단 덩이마다, 사전에 그 표기·한자 짝이 있으면 True"""
    auto, cand, _ = D; ok = [False] * len(meta); k = 0
    while k < len(meta):
        if out[k]:
            j = k + 1
            while j < len(meta) and out[j] and meta[j][0] != ' ': j += 1
            form = ''.join(meta[x][0] for x in range(k, j)); hz = ''.join(out[x] for x in range(k, j))
            hit = auto.get(form) == hz or hz in cand.get(form, [])
            for x in range(k, j): ok[x] = hit
            k = j
        else: k += 1
    return ok

stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M'); RES = {'날짜': stamp, '시험': sorted(set(TWORK)), '조각': len(TEST)}
if LH_HOLD:   # 뺀 작품이 없는 사전으로 사전 방식도 같은 조각에서 채점
    RES['사전방식(사이트)'] = dict(score_st([decide_dict(ch, D) for ch in TEST])[0])
    for w in HOLD: RES['작품별 사전방식 ' + w] = dict(score_st([decide_dict(ch, D) for ch, x in zip(TEST, TWORK) if x == w])[0])
else:
    RES['사전방식(사이트)'] = {"정답병기": 2440, "자동_맞음": 1154, "자동_틀림": 97, "후보_안에_정답": 343, "후보_밖": 62, "못잡음": 784, "자동병기_전체": 1510, "정답에_없는_자리에_자동병기": 190}
for nm, fn in MODELS:
    CF = f'{LOGD}/llm_hanja_cache_{nm}_shot{len(SHOTS)}.json'; cache = json.load(open(CF)) if os.path.exists(CF) else {}
    todo = [i for i, ch in enumerate(TEST) if ''.join(x[0] for x in ch) not in cache]
    print(f'\n[{nm}] 물을 조각 {len(todo)} / {len(TEST)}', flush=True); t0 = time.time()
    def ask(i):
        ch = TEST[i]
        for t in range(4):
            try: return i, fn(messages(ch))
            except Exception as e:
                err = str(e)
                if '401' in err or '402' in err: return i, 'ERR:' + err
                time.sleep(3 + 5 * t)
        return i, 'ERR:' + err
    with cf.ThreadPoolExecutor(LH_W) as ex:
        for n, (i, ans) in enumerate(ex.map(ask, todo)):
            if ans.startswith('ERR:'):
                print('오류', ans[:200], flush=True)
                if '401' in ans or '402' in ans: break
                continue
            cache[''.join(x[0] for x in TEST[i])] = ans
            if n % 20 == 19: json.dump(cache, open(CF, 'w'), ensure_ascii=False); print(f'  {n + 1}/{len(todo)}  {int(time.time() - t0)}초', flush=True)
    json.dump(cache, open(CF, 'w'), ensure_ascii=False)
    st_llm, st_chk = [], []; bad = 0
    for ch in TEST:
        ans = cache.get(''.join(x[0] for x in ch)); out = parse(ch, ans) if ans else None
        if out is None: bad += 1; out = [None] * len(ch)
        ok = dict_ok(ch, out)
        st_llm.append([(c, h, f, sk, 'auto' if out[k] else 'none', out[k], [out[k]] if out[k] else []) for k, (c, h, f, sk) in enumerate(ch)])
        st_chk.append([(c, h, f, sk, ('auto' if ok[k] else 'cand') if out[k] else 'none', out[k] if ok[k] else None, [out[k]] if out[k] else []) for k, (c, h, f, sk) in enumerate(ch)])
    R1, ex1, w1, m1 = score_st(st_llm); R2, *_ = score_st(st_chk)
    if LH_HOLD:
        for w in HOLD:
            RES['작품별 ' + nm + ' ' + w] = {'LLM만': dict(score_st([a for a, x in zip(st_llm, TWORK) if x == w])[0]),
                                           'LLM+사전 검사': dict(score_st([a for a, x in zip(st_chk, TWORK) if x == w])[0])}
    RES[nm] = {'원문을 바꿔서 버린 조각': bad, 'LLM만': dict(R1), 'LLM+사전 검사': dict(R2),
               '헛병기 예': random.sample(ex1, min(40, len(ex1))), '틀린 한자 예': w1[:40], '못잡음 많은 것': m1.most_common(30)}
    print(f'[{nm}] 버린 조각 {bad}', flush=True)

keys = ['정답병기', '자동_맞음', '자동_틀림', '후보_안에_정답', '후보_밖', '못잡음', '자동병기_전체', '정답에_없는_자리에_자동병기']
cols = [('사전(사이트)', RES['사전방식(사이트)'])] + [(f'{nm} 단독', RES[nm]['LLM만']) for nm, _ in MODELS] + [(f'{nm}+사전', RES[nm]['LLM+사전 검사']) for nm, _ in MODELS]
print('\n[' + ', '.join(sorted(set(TWORK))) + ' 한자 병기] ' + ('(일부 조각만)' if LH_N else ''))
print(f"{'':24}" + ''.join(f'{c:>14}' for c, _ in cols))
for k in keys: print(f'{k:24}' + ''.join(f'{r.get(k, 0):>14}' for _, r in cols))
for c, r in cols:
    a = r.get('자동_맞음', 0); w = r.get('자동_틀림', 0) + r.get('정답에_없는_자리에_자동병기', 0); g = r.get('정답병기', 1)
    print(f'  {c}: 정답 병기 가운데 자동으로 맞게 단 몫 {100 * a / g:.1f}%, 자동으로 단 것 가운데 틀리거나 헛단 몫 {100 * w / max(1, r.get("자동병기_전체", 0)):.1f}%')
def line(r):
    a = r.get('자동_맞음', 0); w = r.get('자동_틀림', 0) + r.get('정답에_없는_자리에_자동병기', 0)
    return f"맞게 {100 * a / max(1, r.get('정답병기', 0)):.1f}% / 틀리거나 헛단 {100 * w / max(1, r.get('자동병기_전체', 0)):.1f}% (정답 {r.get('정답병기', 0)})"
if LH_HOLD:
    print('\n[작품별]')
    for w in HOLD:
        print(f'  {w}\n    사전: ' + line(RES['작품별 사전방식 ' + w]))
        for nm, _ in MODELS:
            print(f'    {nm} 단독: ' + line(RES['작품별 ' + nm + ' ' + w]['LLM만']) + f'\n    {nm}+사전: ' + line(RES['작품별 ' + nm + ' ' + w]['LLM+사전 검사']))
for nm, _ in MODELS:
    print(f'\n[{nm}] 헛병기 예:', ', '.join(RES[nm]['헛병기 예'][:25])); print(f'[{nm}] 틀린 한자 예:', ', '.join(RES[nm]['틀린 한자 예'][:25]))
os.makedirs(LOGD, exist_ok=True); fn = f'{LOGD}/llm_hanja_{stamp}.json'
json.dump(RES, open(fn, 'w'), ensure_ascii=False, indent=1); print('저장', fn)
