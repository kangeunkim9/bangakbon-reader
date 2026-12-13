# 정답에 빠진 행 가운데 자리를 자동으로 정하기 어려운 것(면 첫 행, 권 첫머리 제목 등)의 정답 앞뒤 글을 보여 주는 셀(Colab).
# 쓰는 법: exec(requests.get(RAW + 'training/probes/gt_peek.py').text)
# 가장 최근 '기록/정답_반영_*.json'에서 고른다. 고치기 전 원본(백업)이 있으면 원본을 읽는다. 정답 글은 화면에만 찍고 저장하지 않는다.
import requests
_src = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/probes/gt_apply.py').text
exec(_src[:_src.index('R = json.load')])
LOG = ROOT + '/기록/' + sorted(f for f in os.listdir(ROOT + '/기록') if nfc(f).startswith('정답_반영_') and f.endswith('.json'))[-1]   # 드라이브 이름이 NFD일 수 있어 glob 대신; J = json.load(open(LOG))
BKD = J['원본']; print('기록:', LOG)
PK_W = globals().get('PK_W', 160)
for r in J['고친 것'] + J['손으로 고칠 것']:
    if r['종류'] != '정답에 빠진 행': continue
    ctx, seg = nfc(r['정답(앞뒤 포함)']), nfc(r['정답(그 자리)'])
    if ctx.find(seg) != 0 and r.get('앞 행 정답'): continue
    path = r.get('파일')
    if not path:
        work = find_work(nfc(r['작품']))
        path = [os.path.join(d, f) for d, _, fs in os.walk(work) for f in fs if nfc(f) == nfc(r['정답 파일'])][0]
    bk = os.path.join(BKD, os.path.relpath(path, VD)); src = bk if os.path.exists(bk) else path
    raw = read_raw(src)[0]; view = nfc(pua_view(raw)[0]) if re.search('[-]', raw) else nfc(raw)
    ts = tok_spans(view); hits = find_seq(ts, toks(ctx)[:8], int(float(r.get('줄') or 0)), view)
    fix = nfc(str(r.get('고칠 글') or r['판독']))
    print('\n##', fix[:16], '|', nfc(r['면'])[-26:], '| 원본' if src == bk else '| 지금 파일', '| 찾은 곳', len(hits))
    if hits:
        a = ts[hits[0]][1]; print(repr(view[max(0, a - PK_W):a]), '▶', repr(view[a:a + PK_W]))
