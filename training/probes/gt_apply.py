# 정답 검토 결과를 검증 작품 정답 파일에 반영(Colab). 모델은 쓰지 않는다.
# 쓰는 법(셀): GA_DRY=True; exec(requests.get(RAW + 'training/probes/gt_apply.py').text)   ← 먼저 미리 보기
#             GA_DRY=False; exec(...)                                                     ← 실제로 고치기
# 읽는 것: '8_검증용_작품/정답_검토_결과.json'에서 '판독 맞음'(예전 이름 '정답 틀림')으로 고른 자리
#   - 정답에 빠진 행: 그 자리(앞 정답 글자 뒤)에 '고칠 글'을 끼워 넣는다
#   - 정답 글자 다름/없음/더 있음: 앞뒤 정답 글자로 자리를 찾아 그 글자를 '고칠 글'(또는 판독)로 바꾼다
#   - '고칠 글'이 한글이 아닌 메모(띄어쓰기·문장부호가 섞인 글)이거나 자리를 하나로 못 찾으면 고치지 않고 '손으로 고칠 것' 목록에 남긴다
# 고치기 전 원본은 '8_검증용_작품/_정답_원본_<날짜>/'에 같은 폴더 구조로 복사해 둔다.
# 고친 파일은 한글을 NFC로 맞춰 저장한다(뜻은 같고, 현대 음절만 한 글자로 합쳐짐). 옛 한컴 코드(PUA) 파일은 그 코드를 그대로 두고, 넣는 글도 같은 코드로 바꿔 넣는다.
# 기록: '기록/정답_반영_<시각>.json' (고친 것, 손으로 고칠 것)
import os, re, json, glob, shutil, datetime, unicodedata, difflib
nfc = lambda s: unicodedata.normalize('NFC', s)
ROOT = '/content/drive/MyDrive/고소설_판독기'
VD = glob.glob(ROOT + '/8_*')[0]
DRY = globals().get('GA_DRY', True)
HG = re.compile(r'[ᄀ-ᅟꥠ-꥿]+[ᅠ-ᆧힰ-ퟆ]+[ᆨ-ᇿퟋ-ퟻ]*|[가-힣]')
toks = lambda s: HG.findall(nfc(s))
OKCH = re.compile(r'^[ᄀ-ᇿꥠ-꥿ힰ-퟿가-힣ㄱ-ㆎ□〃〔〕]+$')

def find_work(name):
    n = re.match(r'(\d+)\.', name).group(1)
    c = [d for d in glob.glob(VD + '/*/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', nfc(os.path.basename(d)))]
    return c[0] if c else None

def read_raw(path):
    b = open(path, 'rb').read()
    if b[:2] in (b'\xff\xfe', b'\xfe\xff'): return b.decode('utf-16'), 'utf-16'
    if b[:3] == b'\xef\xbb\xbf': return b[3:].decode('utf-8'), 'utf-8-sig'
    try: return b.decode('utf-8'), 'utf-8'
    except UnicodeDecodeError: return b.decode('cp949'), 'cp949'

def tok_spans(text):
    # 채점(read_gt)처럼 <...> 꼬리표 안의 글(<pb n='진대방, 1a'> 등)은 빼고 센다
    tags = [(m.start(), m.end()) for m in re.finditer(r'<[^>]*>', text)]; out, k = [], 0
    for m in HG.finditer(text):
        while k < len(tags) and tags[k][1] <= m.start(): k += 1
        if k < len(tags) and tags[k][0] <= m.start() < tags[k][1]: continue
        out.append((nfc(m.group()), m.start(), m.end()))
    return out

# 옛 한컴 코드(PUA)로 된 정답 파일도 고칠 수 있게: 글자마다 풀어서 자리를 찾고, 넣는 글은 다시 같은 코드로 바꿔 넣는다
try: import hypua2jamo
except ImportError:
    import subprocess, sys; subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'hypua2jamo'], check=False); import hypua2jamo
REV = {}
for cp in range(0xE000, 0xF900):
    d = hypua2jamo.translate(chr(cp), composed=True)
    if d != chr(cp): REV.setdefault(nfc(d), chr(cp))
def pua_view(raw):
    """PUA 글을 풀어 쓴 글과, 풀어 쓴 글의 각 위치가 원래 글 어디인지(시작 위치) 목록"""
    out, pos = [], []
    for i, ch in enumerate(raw):
        d = hypua2jamo.translate(ch, composed=True) if '\ue000' <= ch <= '\uf8ff' else ch
        out.append(d); pos += [i] * len(d)
    pos.append(len(raw)); return ''.join(out), pos
def pua_encode(s):
    return ''.join(REV.get(t, t) for t in re.findall(HG.pattern + '|.', nfc(s)))

def find_seq(ts, seq, line_hint, text):
    """ts(글자, 시작, 끝) 안에서 seq가 이어 나오는 곳들. 여러 곳이면 줄 번호가 가까운 것 하나"""
    if not seq: return []
    hits = [i for i in range(len(ts) - len(seq) + 1) if all(ts[i + j][0] == seq[j] for j in range(len(seq)))]
    if len(hits) > 1 and line_hint:
        ln = lambda i: text.count('\n', 0, ts[i][1]) + 1
        best = min(abs(ln(i) - line_hint) for i in hits); hits = [i for i in hits if abs(ln(i) - line_hint) == best]
    return hits

# 표기만 다른 글자(ᄃᆡ/대 등)를 같게 보려고: 자모로 풀고 아래아를 ㅏ로
loose = lambda t: unicodedata.normalize('NFD', t).replace('\u119e', '\u1161').replace('\u11a1', '\u1162').replace('\u11a2', '\u1161')

# GA_RESTORE=True: 가장 최근 반영을 되돌린다(백업 원본을 제자리로 복사하고, 그때 고친 자리를 '반영 완료'에서 뺀다)
if globals().get('GA_RESTORE'):
    _lg = ROOT + '/기록/' + sorted(f for f in os.listdir(ROOT + '/기록') if nfc(f).startswith('정답_반영_') and f.endswith('.json'))[-1]
    _J = json.load(open(_lg)); _n = 0
    for d, _, fs in os.walk(_J['원본']):
        for f in fs:
            src = os.path.join(d, f); dst = os.path.join(VD, os.path.relpath(src, _J['원본']))
            if not DRY: shutil.copy2(src, dst)
            _n += 1
    _apl = VD + '/정답_반영_완료.json'
    if os.path.exists(_apl) and not DRY:
        json.dump(sorted(set(json.load(open(_apl))) - {x['_rid'] for x in _J['고친 것']}), open(_apl, 'w'), ensure_ascii=False)
    if not DRY: os.rename(_lg, _lg.replace('.json', '_되돌림.json'))
    print('되돌린 파일', _n, '개', '(미리 보기)' if DRY else '', _lg); raise SystemExit

R = json.load(open(VD + '/정답_검토_결과.json'))
# 이미 반영한 자리는 다시 고치지 않는다(같은 행을 두 번 끼워 넣지 않게)
APL = VD + '/정답_반영_완료.json'; APPLIED = set(json.load(open(APL))) if os.path.exists(APL) else set()
todo = [dict(r, _rid=k) for k, r in R.items() if r.get('고른 것') in ('판독 맞음', '정답 틀림', '둘 다 틀림') and k not in APPLIED]
print(f'검토한 자리 {len(R)}곳 중 정답을 고칠 자리 {len(todo)}곳', '(미리 보기)' if DRY else '')
stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H%M'); BK = VD + f'/_정답_원본_{stamp[:10]}'
FILES, DONE, MANUAL = {}, [], []
GA_BEFORE = {nfc(k): v for k, v in globals().get('GA_BEFORE', {}).items()}
for r in todo:
    why = None; fix = nfc(str(r.get('고칠 글') or r.get('판독') or '')).strip().replace('"', '〃')   # 반복 부호를 " 로 친 것은 〃로
    work = find_work(nfc(r['작품'])); gname = nfc(r['정답 파일'])
    path = None
    if work:
        for d, _, fs in os.walk(work):
            for f in fs:
                if nfc(f) == gname: path = os.path.join(d, f)
    if any(nfc(k) in fix for k in globals().get('GA_SKIP', [])) or re.match(r'(\d+)\.', nfc(r['작품'])).group(1) in globals().get('GA_SKIP_WORKS', []):
        why = '이번에는 건너뜀(GA_SKIP)'
    elif not path: why = '정답 파일을 못 찾음'
    elif not OKCH.match(fix.replace(' ', '') if r['종류'] != '정답에 빠진 행' else fix): why = '고칠 글이 메모로 보임(손으로 고칠 것)'
    if not why:
        if path not in FILES:
            raw, enc = read_raw(path)
            pua = bool(re.search('[\ue000-\uf8ff]', raw))
            FILES[path] = {'text': raw if pua else nfc(raw), 'pua': pua, 'enc': 'utf-8-sig' if enc == 'cp949' else enc, 'n': 0}
        F = FILES[path]
    if not why:
        text = F['text']; line = int(float(r.get('줄') or 0))
        if F['pua']:   # 풀어 쓴 글에서 찾고, 위치는 원래 글로 되돌린다
            view, pmap = pua_view(text); ts = [(t, pmap[a], pmap[b] if b < len(pmap) else len(text)) for t, a, b in tok_spans(view)]
            ins = pua_encode(fix)
        else:
            ts = tok_spans(text); ins = fix
        if r['종류'] == '정답에 빠진 행':
            # 끼울 자리: 앞 행의 정답 끝 바로 뒤. 앞 행 정답이 없으면(면 첫 행) 자리를 믿을 수 없어 손으로 정한다(GA_BEFORE)
            prev = toks(r.get('앞 행 정답', ''))[-10:]; before, after = prev, []
            ctx = toks(r['정답(앞뒤 포함)']); seg = toks(r['정답(그 자리)'])
            si = next((k for k in range(len(ctx) - len(seg) + 1) if ctx[k:k + len(seg)] == seg), 0)
            if not prev and si >= 10: before = prev = ctx[si - 10:si]   # 앞 행 정답이 없어도 그 자리 앞 정답 글 10자가 있으면 그 뒤에
            hits = find_seq(ts, before, line, text) if before else []
            if not prev:   # 자리는 못 정해도, 이미 정답에 있는지는 본다
                h0 = find_seq(ts, ctx[:8], line, text)
                if len(h0) == 1:
                    fk = [loose(t) for t in toks(fix)]; win = [loose(t[0]) for t in ts[max(0, h0[0] - 60):h0[0] + 60]]
                    b0 = max((difflib.SequenceMatcher(None, fk, win[k:k + len(fk)]).ratio() for k in range(max(1, len(win) - len(fk) + 1))), default=0)
                    if b0 >= 0.75: why = f'이미 정답에 있음(비슷한 정도 {b0:.2f})'
            if not prev and not why:   # 면 첫 행(권 첫머리 제목·회목 등): 이야기가 시작되는 말(화셜·각셜·ᄎᆞ셜 등)이나 머리말(…교정자) 바로 뒤 본문 앞에 끼운다
                cs = nfc(r['정답(앞뒤 포함)']); op = [cs.find(w) for w in ('화셜', '각셜', 'ᄎᆞ셜', '챠셜', 'ᄌᆡ셜', '차셜') if cs.find(w) >= 0]
                if op: after = toks(cs[min(op):])[:8]
                elif '교정자' in cs: after = toks(cs[cs.rfind('교정자') + 3:])[:8]
                if after: hits = find_seq(ts, after, line, text)
            mk = [k for k in GA_BEFORE if k in fix]
            if mk:   # GA_BEFORE={'끼울 글 일부': ('바로 뒤에 오는 정답 글', '끼울 글(비우면 그대로)')}
                why = None; before, after = [], toks(GA_BEFORE[mk[0]][0]); hits = find_seq(ts, after, line, text)
                if GA_BEFORE[mk[0]][1]: fix = nfc(GA_BEFORE[mk[0]][1]); ins = pua_encode(fix) if F['pua'] else fix
            if why: pass
            elif len(hits) != 1: why = '면 첫 행이라 끼울 자리를 손으로 정해야 함' if not prev and not mk and not after else f'끼울 자리를 하나로 못 찾음({len(hits)}곳)'
            else:
                at_tok = hits[0] + (len(before) if before and not after else 0)
                # 이미 정답에 있는지(표기만 조금 다른 것 포함): 그 자리 앞뒤 60글자 안에서 비슷한 줄을 찾는다
                fk = [loose(t) for t in toks(fix)]; win = [loose(t[0]) for t in ts[max(0, at_tok - 60):at_tok + 60]]
                best = max((difflib.SequenceMatcher(None, fk, win[k:k + len(fk)]).ratio() for k in range(max(1, len(win) - len(fk) + 1))), default=0)
                if best >= 0.75: why = f'이미 정답에 있음(비슷한 정도 {best:.2f})'
                elif after:
                    at = ts[hits[0]][1]
                    F['text'] = text[:at] + ins + text[at:]; F['n'] += 1; DONE.append({**r, '파일': path, '한 일': f'끼워 넣음: [{fix}]{"".join(after[:5])}…'})
                else:
                    at = ts[hits[0] + len(before) - 1][2]
                    F['text'] = text[:at] + ins + text[at:]; F['n'] += 1; DONE.append({**r, '파일': path, '한 일': f'끼워 넣음: …{"".join(before[-5:])}[{fix}]'})
        else:
            m = re.match(r'^(.*)\[(.*)\](.*)$', nfc(r['정답(앞뒤 포함)']))
            if not m: why = '정답 앞뒤 글을 못 읽음'
            else:
                pre, g, post = toks(m.group(1)), toks(m.group(2)), toks(m.group(3))
                hits = find_seq(ts, pre + g + post, line, text)
                if len(hits) != 1: why = f'고칠 자리를 하나로 못 찾음({len(hits)}곳)'
                else:
                    i = hits[0] + len(pre)
                    if g: a, b = ts[i][1], ts[i + len(g) - 1][2]
                    else: a = b = ts[i - 1][2]
                    F['text'] = text[:a] + ins + text[b:]; F['n'] += 1
                    DONE.append({**r, '파일': path, '한 일': f'{"".join(pre)}[{"".join(g)}→{fix}]{"".join(post)}'})
    if why: MANUAL.append({**r, '못 고친 까닭': why})

print(f'자동으로 고칠 곳 {len(DONE)}곳, 손으로 고칠 곳 {len(MANUAL)}곳')
for d in DONE: print('  고침', nfc(d['작품'])[:12], d['면'][-16:], d['한 일'][:60])
for m_ in MANUAL: print('  손으로', nfc(m_['작품'])[:12], m_['면'][-16:], m_['못 고친 까닭'], '|', str(m_.get('고칠 글'))[:40])
if not DRY:
    for path, F in FILES.items():
        if not F or not F['n']: continue
        rel = os.path.relpath(path, VD); dst = os.path.join(BK, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst): shutil.copy2(path, dst)
        open(path, 'w', encoding=F['enc'], newline='').write(F['text'])
    json.dump(sorted(APPLIED | {d['_rid'] for d in DONE}), open(APL, 'w'), ensure_ascii=False)
    os.makedirs(ROOT + '/기록', exist_ok=True)
    fn = ROOT + f'/기록/정답_반영_{stamp}.json'
    json.dump({'고친 것': DONE, '손으로 고칠 것': MANUAL, '원본': BK}, open(fn, 'w'), ensure_ascii=False, indent=1)
    print('반영함. 원본:', BK, '\n기록:', fn)
