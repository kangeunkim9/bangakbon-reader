# LLM이 문맥을 보고 '달아야 할 말'만 골라 한자를 병기하면 사람 정답과 얼마나 맞는지 재기(Colab, GPU 필요 없음)
# 2026-12-18 병기 기준 + 저장소 주인이 직접 단 정답(유이양문록 권11, 검증 작품)으로 잰다. 사전 방식(병기 창) 점수와 견주려는 것.
# 쓰는 법(셀):
#   LS_N=0; exec(requests.get(RAW + 'training/probes/llm_hanja_select_probe.py').text)   # 0이면 전부, 숫자면 그만큼 조각만(빨리 보기)
#   LS_MODE='wide'(넉넉히 달기) 또는 'pick'(판독기 사전 후보 목록 안에서만 고르기), LS_ONLY=['deepseek'] 처럼 모델 고르기
# 키: Colab 보안 비밀 DEEPSEEK_KEY, ANTHROPIC_KEY(또는 CLAUDE_KEY), GEMINI_KEY 가운데 있는 것만 잰다. 코드·저장소에 키를 넣지 않는다.
#   모델 이름 바꾸기: LS_DEEPSEEK(기본 deepseek-chat), LS_CLAUDE(기본 claude-sonnet-5-5), LS_GEMINI(기본 gemini-3.6-flash)
# 정답: 드라이브 5_한자_병기/유이양문록_권11_한자병기_정답/*_작업_<n>_한자병기_정답.txt (표기(漢字) 꼴). 저장소에 넣지 않는다.
#   작업_1은 병기 예(LLM에게 보여 줌)로만 쓰고, 작업_2부터 시험으로 쓴다(예와 시험이 겹치지 않게).
# 채점: 한글 글자(공백·문장부호 빼고)의 끝 자리·길이·한자가 모두 같으면 맞음. 같은 말은 파일에서 처음 나올 때만 센다(정답 규칙과 같음).
#   'LLM만': LLM이 단 것 전부 / 'LLM+음 검사': 한자 음의 첫소리가 표기와 맞는 것만(옛 표기 ㄷ~ㅈ, ㄴ·ㄹ~ㅇ 등 느슨하게)
# 결과: 드라이브 기록/llm_hanja_select_<시각>.json, 답은 기록/llm_hanja_select_cache_<모델>.json에 모아 두어 끊겨도 이어서 한다.
# 본문 조각(장서각 공개 전사문)이 LLM 회사 서버로 간다. 이용자 화면 기능과 같은 조건.
import os, re, json, glob, time, difflib, datetime, unicodedata, collections, requests, concurrent.futures as cf
from google.colab import userdata
ROOT = globals().get('LS_ROOT', '/content/drive/MyDrive/방각본_판독기')
GOLD = globals().get('LS_GOLD', ROOT + '/5_한자_병기/유이양문록_권11_한자병기_정답'); LOGD = ROOT + '/기록'
LS_N = globals().get('LS_N', 0); LS_W = globals().get('LS_W', 6); LS_CH = globals().get('LS_CH', 700)
N = lambda s: unicodedata.normalize('NFC', s)
HZ = r'[㐀-鿿豈-﫿]'
ANN = re.compile(r'\((' + HZ + r'+)\)')
G0 = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|.', re.S)
isH = lambda g: bool(re.match(r'[가-힣ᄀ-ᇿ]', g))


def spans(text):
    """'표기(漢字)'가 든 글 → (한자 뺀 글, {(끝 자리, 길이): 한자}, {(끝, 길이): 표기}). 자리는 한글 글자 흐름에서 센다"""
    plain, sp, fm, k, last = [], {}, {}, 0, 0
    for m in ANN.finditer(text):
        seg = G0.findall(text[last:m.start()])
        for g in seg:
            plain.append(g)
            if isH(g): k += 1
        hz = m.group(1); n = len(hz)
        hs = [g for g in seg if isH(g)]
        if len(hs) >= n: sp[(k, n)] = hz; fm[(k, n)] = ''.join(hs[-n:])
        last = m.end()
    plain += G0.findall(text[last:])
    return ''.join(plain), sp, fm


def first_only(sp, fm):
    seen, out = set(), {}
    for key in sorted(sp):
        f = fm.get(key)
        if f in seen: continue
        seen.add(f); out[key] = sp[key]
    return out


def find_dir(path):   # 드라이브 이름이 NFD로 보일 때도 찾게 한 단계씩 NFC로 맞춘다
    cur = '/'
    for part in path.strip('/').split('/'):
        hit = [x for x in os.listdir(cur) if N(x) == N(part)] if os.path.isdir(cur) else []
        if not hit: raise SystemExit('정답 폴더를 못 찾았어요: ' + os.path.join(cur, part) + ' / 있는 것: ' + ', '.join(sorted(os.listdir(cur))[:30]))
        cur = os.path.join(cur, hit[0])
    return cur
GOLD = find_dir(GOLD)
files = sorted([os.path.join(GOLD, f) for f in os.listdir(GOLD) if f.endswith('.txt') and re.search(r'작업_(\d+)', N(f))],
               key=lambda f: int(re.search(r'작업_(\d+)', N(f)).group(1)))
if not files: raise SystemExit('정답 파일이 없어요: ' + GOLD + ' / ' + ', '.join(os.listdir(GOLD)[:20]))
print('정답 파일', len(files), flush=True)
DOCS = []
for f in files:
    t = N(open(f, encoding='utf-8').read())
    t = '\n'.join(l for l in t.splitlines() if not l.startswith('#'))
    p, sp, fm = spans(t); DOCS.append({'name': os.path.basename(f), 'raw': t, 'plain': p, 'gold': first_only(sp, fm), 'fm': fm})
EX = DOCS[0]['raw'][:1400].rsplit('\n', 1)[0]   # 병기 예(작업_1 앞부분)
TESTD = DOCS[1:]
CRIT = '''한자를 다는 말: 지명·국가명, 역사적·제도적 뜻이 있는 관직명, 사자성어·관용적 한자 표현, 고사·전고(글자 수와 관계없이), 연호·왕조명, 문헌명·작품명, 역사적 제도와 의례를 나타내는 어려운 말, 한자를 달아야 뜻이 분명해지는 말(지금 말과 뜻이 다르거나, 옛 글에서만 쓰여 뜻을 알기 어려운 한자어 포함).
달지 않는 말: 인명(자·호 포함), 부인·쇼져·공ᄌᆞ 같은 호칭, 승샹·장군 같은 익숙한 관직명, 부모·혼인·은혜·평생처럼 지금도 쉽게 쓰는 한자어, 단독 성씨와 성씨+호칭, 관용적 뜻이 없는 한자어의 단순한 나열, 고유어·조사·어미.
같은 말이라도 문맥에 따라 쓰임이 다르면 따로 판단한다. 한자를 확정하기 어려우면 달지 않는다.'''
SYS = ('너는 조선 후기 한글 고소설 전사문에 한자를 병기하는 연구 보조자다. 기준은 다음과 같다.\n' + CRIT +
       '\n병기는 그 말 바로 뒤에 괄호로 붙인다. 예: 구뎡단심(九鼎丹心)으로. 표기는 옛 표기 그대로 두고, 본문의 글자·띄어쓰기·줄바꿈을 하나도 바꾸지 않는다. '
       '설명 없이 병기한 본문만 돌려준다.')

# 방식(LS_MODE): 'free' 기준대로 달기(기본) / 'wide' 후보로 쓸 것이니 넉넉히 달기 / 'pick' 사전 후보 목록을 주고 그 안에서만 고르기
LS_MODE = globals().get('LS_MODE', 'free')
if LS_MODE == 'wide':
    SYS += (' 이 결과는 사람이 검토할 후보로만 쓰인다. 기준에 맞을 가능성이 있는 한자어는 빠뜨리지 말고 넉넉히 달아라. '
            '다만 부모·평생 같은 쉬운 일상 한자어, 인명·호칭, 한 글자 말은 달지 않고, 한자를 모르면 지어내지 말고 달지 않는다.')
if LS_MODE == 'pick':
    SYS += (' 사용자가 본문과 함께 사전 후보 목록(표기: 한자1/한자2/…)을 준다. 병기는 이 목록에 있는 표기에만, 목록에 있는 한자 가운데서만 고른다. '
            '목록에 없는 한자를 쓰지 않는다. 문맥에 맞는 한자가 목록에 없거나 기준상 달 말이 아니면 달지 않는다. '
            '이 결과는 사람이 검토할 후보로 쓰이니 기준에 맞을 가능성이 있으면 단다.')
    _W = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
    _D = requests.get(_W + 'web/hj_dict.json', timeout=120).json(); _SYD = requests.get(_W + 'web/hj_sy.json', timeout=300).json()
    _src = requests.get(_W + 'training/hj_dict_sy.py', timeout=60).text
    exec(_src[_src.index('L_D, L_T'):_src.index('\nHZ =')], globals()); sykey = key   # 옛 표기 → 현대 음 열쇠
    _A, _C, _X = _D['a'], _D['c'], set(_D.get('x', []))
    def dict_cands(chunk):
        out = {}
        for tok in chunk.split():
            g = [x for x in G0.findall(N(tok)) if isH(x)]
            for i in range(len(g)):
                for L in range(2, min(8, len(g) - i) + 1):
                    f = ''.join(g[i:i + L])
                    if f in _X: continue
                    hs = ([_A[f]] if f in _A else []) + list(_C.get(f, []))
                    if L >= 4:
                        v = _SYD.get(sykey(f)); hs += ([v] if isinstance(v, str) else (v or []))
                    hs = [h for h in dict.fromkeys(hs) if len(h) == L][:4]
                    if hs: out.setdefault(f, hs)
        return out
    print('사전 후보 방식: 조각마다 사전 후보 목록을 함께 보냄', flush=True)


def cut(plain, n=LS_CH):
    out, cur = [], ''
    lines = []
    for line in plain.split('\n'):   # 긴 줄은 띄어쓰기 자리에서 잘라 조각이 n자를 크게 넘지 않게
        while len(line) > n:
            k = line.rfind(' ', 0, n); k = k if k > n // 2 else n
            lines.append(line[:k]); line = line[k:]
        lines.append(line)
    for i, line in enumerate(lines):
        if len(cur) + len(line) > n and cur.strip(): out.append(cur); cur = ''
        cur += line + ('\n' if i + 1 < len(lines) else '')
    if cur.strip(): out.append(cur)
    return out


def messages(chunk):
    return [{'role': 'user', 'content': '아래는 병기 예다.\n\n' + EX},
            {'role': 'assistant', 'content': '예를 보았습니다. 병기할 본문을 주세요.'},
            {'role': 'user', 'content': chunk if LS_MODE != 'pick' else
             chunk + '\n\n[사전 후보]\n' + '\n'.join(f'{f}: ' + '/'.join(h) for f, h in dict_cands(chunk).items())}]


def call_deepseek(msgs):
    r = requests.post('https://api.deepseek.com/chat/completions', timeout=180, headers={'Authorization': 'Bearer ' + KEYS['deepseek']},
                      json={'model': globals().get('LS_DEEPSEEK', 'deepseek-chat'), 'messages': [{'role': 'system', 'content': SYS}] + msgs, 'temperature': 0, 'max_tokens': 12000})
    r.raise_for_status(); return r.json()['choices'][0]['message']['content']
def call_claude(msgs):
    r = requests.post('https://api.anthropic.com/v1/messages', timeout=180,
                      headers={'x-api-key': KEYS['claude'], 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
                      json={'model': globals().get('LS_CLAUDE', 'claude-sonnet-5-5'), 'system': SYS, 'messages': msgs, 'max_tokens': 12000})
    if r.status_code >= 400: raise RuntimeError(f'{r.status_code} {r.text[:300]}')
    return ''.join(b.get('text', '') for b in r.json()['content'])
def call_gemini(msgs):
    m = globals().get('LS_GEMINI', 'gemini-3.6-flash')
    r = requests.post(f'https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent', timeout=180,
                      headers={'x-goog-api-key': KEYS['gemini'], 'content-type': 'application/json'},
                      json={'systemInstruction': {'parts': [{'text': SYS}]},
                            'contents': [{'role': 'model' if x['role'] == 'assistant' else 'user', 'parts': [{'text': x['content']}]} for x in msgs],
                            'generationConfig': {'temperature': 0, 'maxOutputTokens': 12000}})
    if r.status_code >= 400: raise RuntimeError(f'{r.status_code} {r.text[:300]}')
    return ''.join(p.get('text', '') for p in r.json()['candidates'][0]['content']['parts'])
KEYS = {}
for nm, secs in (('deepseek', ['DEEPSEEK_KEY']), ('claude', ['ANTHROPIC_KEY', 'CLAUDE_KEY', 'CLAUDE_API_KEY', 'ANTHROPIC_API_KEY']), ('gemini', ['GEMINI_KEY', 'GEMINI_API_KEY', 'GOOGLE_API_KEY'])):
    for sec in secs:
        try:
            v = userdata.get(sec)
            if v: KEYS[nm] = v; break
        except Exception: pass
MODELS = [(nm, fn) for nm, fn in (('deepseek', call_deepseek), ('claude', call_claude), ('gemini', call_gemini)) if nm in KEYS and nm in globals().get('LS_ONLY', [nm])]   # LS_ONLY=['claude'] 처럼 고를 수 있음
print('잴 모델', [m for m, _ in MODELS], flush=True)
if not MODELS: raise SystemExit('Colab 보안 비밀에 DEEPSEEK_KEY·ANTHROPIC_KEY·GEMINI_KEY 가운데 하나 이상을 넣고 이 노트북에 접근을 허용해 주세요.')

# 한자 음 검사용 글자 뜻풀이(사이트 파일): 한자 → '뜻 음'
HUN = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/web/hj_hun.json', timeout=60).json()
INI = {}
for k, cs in (('ㅇ', 'ᄋᄂᄅ'), ('ㅈ', 'ᄌᄃᄍ'), ('ㅊ', 'ᄎᄐ'), ('ㄱ', 'ᄀᄁ'), ('ㅅ', 'ᄉᄊ'), ('ㅂ', 'ᄇᄈ')):
    for c in cs: INI[c] = k
ini = lambda s: (lambda c: INI.get(c, c))(unicodedata.normalize('NFD', s or ' ')[0])
def sound_ok(form, hz):
    gs = [g for g in G0.findall(form) if isH(g)]
    if len(gs) != len(hz): return False
    for g, h in zip(gs, hz):
        rd = (HUN.get(h) or '').strip().split()
        if rd and ini(g) != ini(rd[-1]): return False
    return True

TEST = [(di, ch) for di, d in enumerate(TESTD) for ch in cut(d['plain']) if ch.strip()]   # 빈 줄만 있는 조각은 빼기(Claude가 받지 않음)
if LS_N: TEST = TEST[:LS_N]
print('시험 조각', len(TEST), '글자', sum(len(c) for _, c in TEST), flush=True)
nospace = lambda s: re.sub(r'\s', '', s)
os.makedirs(LOGD, exist_ok=True)
RES = {}
for nm, fn in MODELS:
    cpath = f'{LOGD}/llm_hanja_select_cache_{nm}' + ('' if LS_MODE == 'free' else '_' + LS_MODE) + '.json'
    cache = json.load(open(cpath, encoding='utf-8')) if os.path.exists(cpath) else {}
    def ask(ch):
        if ch in cache: return cache[ch]
        for t in range(3):
            try: return fn(messages(ch))
            except Exception as e: print(nm, '다시', t, str(e)[:120], flush=True); time.sleep(5 * (t + 1))
        return ''
    with cf.ThreadPoolExecutor(LS_W) as ex: answers = list(ex.map(ask, [c for _, c in TEST]))
    for (_, ch), a in zip(TEST, answers):
        if a: cache[ch] = a
    json.dump(cache, open(cpath, 'w', encoding='utf-8'), ensure_ascii=False)
    # 조각 답을 원문 조각에 맞춰(글자를 조금 바꾼 답도 difflib로 맞춤) 파일의 한글 글자 자리로 옮긴다
    tot = collections.Counter(); bylen = collections.defaultdict(collections.Counter); wrong = []; extra = collections.Counter(); miss = collections.Counter()
    bad = 0; SYS_SP = collections.defaultdict(dict); SYS_FM = collections.defaultdict(dict); off = collections.Counter(); covered = collections.Counter()
    for (di, ch), a in zip(TEST, answers):
        cg = [g for g in G0.findall(ch) if isH(g)]
        a = N(a or '').strip('`\n ')
        _, asp, afm = spans(a)
        ag = [g for g in G0.findall(ANN.sub('', a)) if isH(g)]
        if ag != cg: bad += 1
        mp = {}
        for blk in difflib.SequenceMatcher(None, ag, cg, autojunk=False).get_matching_blocks():
            for t in range(blk.size): mp[blk.a + t] = blk.b + t
        allowed = dict_cands(ch) if LS_MODE == 'pick' else None
        for (e, n), hz in asp.items():
            idx = [mp.get(x) for x in range(e - n, e)]
            if allowed is not None and idx[0] is not None and None not in idx and hz not in allowed.get(''.join(cg[idx[0]:idx[0] + n]), []): continue
            if None in idx or idx != list(range(idx[0], idx[0] + n)): continue
            pos = (off[di] + idx[-1] + 1, n); SYS_SP[di][pos] = hz; SYS_FM[di][pos] = ''.join(cg[idx[0]:idx[0] + n])
        off[di] += len(cg); covered[di] = off[di]
    for di, d in enumerate(TESTD):
        if di not in covered: continue
        fm = SYS_FM[di]; sys_ = first_only(SYS_SP[di], fm)
        gold = {k: v for k, v in d['gold'].items() if k[0] <= covered[di]}
        for mode, SS in (('LLM만', sys_), ('LLM+음 검사', {k: v for k, v in sys_.items() if sound_ok(fm[k], v)})):
            tp = sum(gold.get(k) == v for k, v in SS.items())
            tot[mode + ' 단 곳'] += len(SS); tot[mode + ' 맞음'] += tp
            if mode == 'LLM만':
                for k, v in SS.items():
                    c = '2자' if k[1] == 2 else ('4자+' if k[1] >= 4 else '그 밖')
                    bylen[c]['단 곳'] += 1; bylen[c]['맞음'] += gold.get(k) == v
                    if k in gold and gold[k] != v: wrong.append((fm[k], v, gold[k]))
                    elif k not in gold: extra[(fm[k], v)] += 1
                for k, v in gold.items():
                    c = '2자' if k[1] == 2 else ('4자+' if k[1] >= 4 else '그 밖')
                    bylen[c]['정답'] += 1
                    if SS.get(k) != v: miss[(d['fm'].get(k), v)] += 1
        tot['정답'] += len(gold)
    r = {'조각': len(TEST), '글자를 바꾼 조각(맞춰서 씀)': bad}
    for mode in ('LLM만', 'LLM+음 검사'):
        n_, tp = tot[mode + ' 단 곳'], tot[mode + ' 맞음']
        r[mode] = {'단 곳': n_, '맞음': tp, '정확도': round(100 * tp / max(1, n_), 1), '정답 중 잡은 비율': round(100 * tp / max(1, tot['정답']), 1)}
    r['정답'] = tot['정답']; r['길이별'] = {c: dict(v) for c, v in bylen.items()}
    r['한자가 다름'] = wrong[:80]; r['정답에 없이 단 것'] = extra.most_common(80); r['못 단 것'] = miss.most_common(80)
    RES[nm] = r; r['방식'] = LS_MODE
    print(f"\n[{nm} / {LS_MODE}] 조각 {len(TEST)}(글자를 바꾼 조각 {bad}, 맞춰서 씀) 정답 {tot['정답']}", flush=True)
    for mode in ('LLM만', 'LLM+음 검사'): print(' ', mode, r[mode], flush=True)
    print('  길이별', r['길이별'], flush=True)
    print('  정답에 없이 단 것(많은 것)', extra.most_common(25), flush=True)
    print('  못 단 것(많은 것)', miss.most_common(25), flush=True)
out = f"{LOGD}/llm_hanja_select_{LS_MODE}_{datetime.datetime.now().strftime('%m%d_%H%M')}.json"
json.dump({'기준': CRIT, '예': '작업_1 앞부분', '시험': [d['name'] for d in TESTD], '결과': RES}, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n결과 →', out)
print('참고: 사전 방식(병기 창, LLM 없음) 권11 아홉 파일 전체: 미리 단 77곳 중 55곳 맞음(정확도 71.4%, 정답 242곳 중 22.7%). 시험 범위가 작업_2~9라 수치를 바로 견줄 때는 조금 다를 수 있음.')
