# 검증 작품 정답 검토 창(Colab). gt_suspects.py가 만든 '정답_의심_자리_*.xlsx'의 자리를 하나씩 행 그림과 함께 보여 주고,
# 사람이 '판독 맞음(정답을 고쳐야 함) / 정답 맞음 / 모르겠음'을 고르게 한다. 고른 것은 드라이브에 바로 저장되고, 다시 열면 이어서 한다.
# 쓰는 법(셀): GR_KIND='정답에 빠진 행'; exec(requests.get(RAW + 'training/probes/gt_review.py').text)
#   GR_KIND: '정답에 빠진 행'(기본), '정답 글자 다름', '정답에 글자 없음', '정답에 글자 더 있음', 또는 None(모두)
#   GR_WORKS=['6.', '149.']처럼 작품 번호 앞부분으로 고를 수 있다. GR_XLSX로 목록 파일을 정할 수 있다(기본은 가장 최근 것).
# 결과: 드라이브 '8_검증용_작품/정답_검토_결과.json' (자리마다 고른 것과 고친 글). 정답 파일은 여기서 고치지 않는다.
# 원문 그림과 정답은 드라이브와 이 런타임 밖으로 내보내지 않는다.
import io, glob, json, os, re, requests, unicodedata
import pandas as pd
EV_A = globals().get('GR_A', 'p7'); EV_B = EV_A; EV_LM = False; EV_AB = []
_es = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/eval_set.py', timeout=60).text
exec(_es[:_es.index('if True:   # 셀에서 exec로 바로 돈다')])
import ipywidgets as W
from IPython.display import display, clear_output
from PIL import Image, ImageDraw

VD = glob.glob(ROOT + '/8_*')[0]
# 드라이브의 한글 파일 이름은 NFD로 올 때가 있어서 glob 대신 이름을 NFC로 맞춰 고른다
XL = globals().get('GR_XLSX') or sorted(os.path.join(VD, f) for f in os.listdir(VD)
                                        if re.match(r'정답_의심_자리_.*\.xlsx$', nfc(f)) and not re.search(r'2026-12-11_(1658|1701)', nfc(f)))[-1]
OUT = VD + '/정답_검토_결과.json'
print('목록:', os.path.basename(XL))
DF = pd.read_excel(XL, sheet_name='의심 자리').fillna('')
KIND = globals().get('GR_KIND', '정답에 빠진 행'); WK = globals().get('GR_WORKS')
if KIND: DF = DF[DF['종류'] == KIND]
if WK: DF = DF[DF['작품'].map(lambda s: any(nfc(str(s)).startswith(w) for w in WK))]
ITEMS = DF.to_dict('records')
rid = lambda r: '|'.join(str(r[k]) for k in ('작품', '면', '행(오른쪽부터)', '종류', '판독', '정답(그 자리)'))
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
todo = [i for i, r in enumerate(ITEMS) if rid(r) not in RES]
print(f'자리 {len(ITEMS)}개, 이미 본 것 {len(ITEMS) - len(todo)}개, 남은 것 {len(todo)}개')

_PG, _FACE = {}, {}
def face_crops(work_name, grp, fname):
    """작품의 그 면을 판독기와 같은 방식으로 나눠 (면 그림, 행 그림들)을 돌려준다(한 번 연 면은 기억해 둔다)"""
    key = (work_name, fname)
    if key in _FACE: return _FACE[key]
    if work_name not in _PG:
        n = int(re.match(r'(\d+)\.', work_name).group(1)); _PG[work_name] = dict(EA['pages'](find_work(n)))
    P = _PG[work_name]; side = ''
    m = re.match(r'(.*) (오른쪽|왼쪽)$', fname)
    pname = fname
    if m and m.group(1) in P: pname, side = m.group(1), m.group(2)
    g = P[pname]()
    if grp == '필사본': faces = B['pilsa_faces'](g)
    else: faces = [(B['norm_width'](im), s, None) for im, s, _ in B['split_spread'](g)]
    for im, s, crops in faces:
        if (s or '') != side: continue
        if crops is None:
            t, bt, cols = B['segment'](im)[:3]; crops = [im.crop((max(0, a - 3), t, c + 3, bt)) for a, c in cols]
        _FACE[key] = (im, crops); return _FACE[key]
    _FACE[key] = (None, []); return _FACE[key]

def png(im):
    b = io.BytesIO(); im.save(b, 'PNG'); return b.getvalue()

def strip(crops, k):
    """찾은 행(붉은 테두리)과 그 양옆 두 행씩을 오른쪽부터 이어 붙인 그림"""
    idx = [j for j in range(k - 2, k + 3) if 0 <= j < len(crops)]
    cs = [crops[j].convert('RGB') for j in idx]; H = max(c.size[1] for c in cs); sc = min(1.0, 520 / H)
    cs = [c.resize((max(1, round(c.size[0] * sc)), max(1, round(c.size[1] * sc)))) for c in cs]
    Wd = sum(c.size[0] + 8 for c in cs) + 8; M = Image.new('RGB', (Wd, max(c.size[1] for c in cs) + 28), 'white'); d = ImageDraw.Draw(M); x = Wd - 8
    for j, c in zip(idx, cs):
        x -= c.size[0]; M.paste(c, (x, 24))
        if j == k: d.rectangle([x - 3, 21, x + c.size[0] + 2, 24 + c.size[1] + 2], outline=(220, 0, 0), width=4)
        d.text((x + 2, 4), str(j + 1), fill=(220, 0, 0) if j == k else (0, 0, 0)); x -= 8
    return M

def mark(a, b):
    """두 글을 맞춰 다른 글자를 색으로 표시한 HTML 두 줄"""
    A, Bt = toks(a), toks(b); ha, hb = [], []
    for op in Lv.opcodes(A, Bt):
        sa, sb = ''.join(A[op.src_start:op.src_end]), ''.join(Bt[op.dest_start:op.dest_end])
        if op.tag == 'equal': ha.append(sa); hb.append(sb)
        else:
            if sa: ha.append(f'<span style="background:#ffd54f">{sa}</span>')
            if sb: hb.append(f'<span style="background:#90caf9">{sb}</span>')
    return ''.join(ha), ''.join(hb)

pos = [0]
img = W.Image(format='png'); head = W.HTML(); body = W.HTML()
fix = W.Textarea(layout=W.Layout(width='95%', height='60px'), description='고칠 글')
bt = {k: W.Button(description=k, layout=W.Layout(width='130px')) for k in ('판독 맞음', '정답 맞음', '모르겠음', '건너뛰기', '이전')}
bt['판독 맞음'].button_style = 'danger'; bt['정답 맞음'].button_style = 'info'
note = W.HTML()

def show():
    if pos[0] >= len(todo):
        head.value = '<b>이 목록은 다 봤어요.</b>'; body.value = ''; img.value = b''; return
    r = ITEMS[todo[pos[0]]]; k = int(r['행(오른쪽부터)']) - 1
    try:
        im, crops = face_crops(nfc(r['작품']), r['묶음'], nfc(r['면']))
        if 0 <= k < len(crops):
            M = strip(crops, k); img.value = png(M); img.width = str(M.size[0]); img.height = str(M.size[1])
            # 붉은 테두리 행을 지금 다시 읽어 보여 준다(행 번호가 어긋났는지 바로 알 수 있게)
            with torch.no_grad():
                pr = EA['svm'](torch.from_numpy(EA['prep_s'](crops[k]))[None].to(DEV)).float()[0]
            now = EA['greedy'](torch.log(pr.clamp_min(1e-9)).cpu().numpy())
            note.value = f"<small>붉은 테두리 행을 지금 읽으면: {now}</small>"
        else:
            img.value = b''; note.value = '<span style="color:#c00">이 면을 다시 나누지 못했어요. 원문을 직접 열어 확인해 주세요.</span>'
    except Exception as ex:
        img.value = b''; note.value = f'<span style="color:#c00">면을 열지 못함: {ex}</span>'
    head.value = (f"<b>{pos[0] + 1} / {len(todo)}</b> &nbsp; {r['작품']} · {r['면']} · 오른쪽부터 {k + 1}행 · <b>{r['종류']}</b> · 행 확신도 {r['행 확신도']}"
                  + (' · 옛/새 표기 차이' if r.get('표기 차이') == 'O' else '') + f"<br><small>정답 파일: {r['정답 파일']} {r['줄']}줄</small>")
    if r['종류'] == '정답에 빠진 행':
        body.value = (f"<div style='font-size:18px;line-height:1.8'>판독(이 행): {r['판독']}<br>정답에서 이 자리: {r['정답(그 자리)'] or '(없음)'}<br>"
                      f"<small>정답 앞뒤: …{r['앞 행 정답']} ‖ {r['정답(앞뒤 포함)']}</small></div>"
                      "<small>원문에 이 행이 있는데 정답에 빠졌으면 아래 '고칠 글'을 원문대로 다듬고 '판독 맞음'을 눌러 주세요.</small>")
        fix.value = r['판독']
    else:
        a, b = mark(r['판독'], r['정답(그 자리)'])
        body.value = (f"<div style='font-size:18px;line-height:1.8'>판독: <b>{a or '(없음)'}</b> &nbsp; 정답: <b>{b or '(없음)'}</b><br>"
                      f"정답 앞뒤: {r['정답(앞뒤 포함)']}</div><small>원문을 보고 판독이 맞으면 '판독 맞음', 정답이 맞으면 '정답 맞음'.</small>")
        fix.value = r['판독']

def save():
    tmp = OUT + '.tmp'; json.dump(RES, open(tmp, 'w'), ensure_ascii=False, indent=0); os.replace(tmp, OUT)

def pick(choice):
    def f(_):
        if pos[0] >= len(todo): return
        r = ITEMS[todo[pos[0]]]
        if choice != '건너뛰기':
            RES[rid(r)] = {'고른 것': choice, '고칠 글': fix.value if choice == '판독 맞음' else '', **{k: str(v) for k, v in r.items()}}
            save()
        pos[0] += 1; show()
    return f
for k in ('판독 맞음', '정답 맞음', '모르겠음', '건너뛰기'): bt[k].on_click(pick(k))
def back(_):
    if pos[0] > 0:
        pos[0] -= 1; RES.pop(rid(ITEMS[todo[pos[0]]]), None); save(); show()
bt['이전'].on_click(back)
if not globals().get('GR_NOUI'):   # gt_review_export.py가 그림만 뽑을 때는 창을 띄우지 않는다
    display(W.VBox([head, img, note, body, fix, W.HBox([bt[k] for k in ('판독 맞음', '정답 맞음', '모르겠음', '건너뛰기', '이전')])]))
    show()
