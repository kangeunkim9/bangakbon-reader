# 판독기에서 고쳐 보낸 면(드라이브 7_보내준_면)으로 공개 자료집(CC BY 4.0)을 만든다. Colab에서 실행.
#   exec(requests.get(RAW + 'training/build_open_dataset.py').text)
# 넣는 면: 이름을 적고 보낸 면만(이름 없이 보낸 면, 판독기를 만들며 보낸 시험 면, 검증 작품과 같은 판의 면은 뺌).
# 같은 면을 여러 번 보냈으면 가장 나중 것만 쓴다.
# 결과: 드라이브 9_공개자료/<OD_NAME>/
#   pages.csv   면마다 한 줄(출처, 기여자, 띄어쓴 글 등)
#   lines.csv   행마다 한 줄(판독기가 읽은 글, 고친 글, 고친 방식, 고친 곳 유형)
#   images/     면 사진(JPEG)
#   README.md   열 설명과 이용 조건(Zenodo에 함께 올림)
import os, json, csv, shutil, glob, unicodedata, collections, requests

try:
    from google.colab import drive; drive.mount('/content/drive')
except Exception: pass
ROOT = os.environ.get('BANGAKBON_ROOT', '/content/drive/MyDrive/방각본_판독기')
INBOX = ROOT + '/7_보내준_면'
OD_NAME = globals().get('OD_NAME', 'bangakbon_corrections_v1')
OUT = ROOT + '/9_공개자료/' + OD_NAME
RAWT = globals().get('RAW', 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/')
exec(requests.get(RAWT + 'training/inbox_filter.py').text)   # why_excluded(), VAL_CNTS
nfc = lambda s: unicodedata.normalize('NFC', str(s or ''))

# 1) 보낸 면을 모두 읽는다
docs, skipped = [], collections.Counter()
for f in sorted(glob.glob(INBOX + '/*/*.json')):
    try: d = json.load(open(f, encoding='utf-8'))
    except Exception: skipped['읽기 실패'] += 1; continue
    by = nfc(d.get('by')).strip()
    if not by: skipped['이름 없음'] += 1; continue
    if by.startswith('Claude 시험'): skipped['시험 면'] += 1; continue
    w = why_excluded(d)
    if w: skipped['검증 작품과 같은 판'] += 1; continue
    if not d.get('lines') or 'cols' not in d: skipped['행 없음'] += 1; continue
    d['_json'], d['_dir'] = f, os.path.dirname(f)
    docs.append(d)

# 2) 같은 면은 가장 나중에 받은 것만
latest = {}
for d in docs:
    k = (nfc(d.get('commons') or d.get('src')), str(d.get('page')), nfc(d.get('side')))
    if k not in latest or str(d.get('receivedAt', '')) > str(latest[k].get('receivedAt', '')): latest[k] = d
pages = sorted(latest.values(), key=lambda d: (nfc(d.get('src')), int(d.get('page') or 0), nfc(d.get('side')) != '오른쪽'))
print('보낸 면', len(docs) + sum(skipped.values()), '/ 넣을 면', len(pages), '(같은 면 다시 보낸 것', len(docs) - len(pages), '뺌) / 뺀 면', dict(skipped))

def edition(d):
    # 판독할 때 고른 판본. 12월 8일 전에 보낸 면에는 kind가 없어 모델 이름으로 필사본과 방각본(경판본·완판본)만 가른다
    k = d.get('kind')
    if k: return {'bang': '경판본', 'wan': '완판본', 'pilsa': '필사본'}.get(k, k)
    return '필사본' if '필사본' in nfc(d.get('model')) else '방각본'

def source_url(d):
    c = nfc(d.get('commons'))
    if c: return 'https://commons.wikimedia.org/wiki/' + (c if c.startswith('File:') else 'File:' + c).replace(' ', '_')
    return ''

# 3) 쓰기
os.makedirs(OUT + '/images', exist_ok=True)
P = open(OUT + '/pages.csv', 'w', encoding='utf-8-sig', newline=''); pw = csv.writer(P)
L = open(OUT + '/lines.csv', 'w', encoding='utf-8-sig', newline=''); lw = csv.writer(L)
pw.writerow(['page_id', 'title', 'source_url', 'page', 'side', 'edition', 'image', 'width', 'height', 'n_lines', 'n_corrected', 'n_added', 'n_removed', 'spaced_text', 'spacing_checked', 'note', 'contributor', 'received_at', 'model'])
lw.writerow(['page_id', 'line_no', 'ocr_text', 'corrected_text', 'status', 'edit_types'])
stat = collections.Counter(); who = collections.Counter(); byed = collections.Counter()
for i, d in enumerate(pages, 1):
    pid = f'p{i:04d}'
    img = nfc(d.get('imageFile')); src_img = os.path.join(d['_dir'], img)
    out_img = f'{pid}.jpg'
    if img and os.path.exists(src_img): shutil.copyfile(src_img, OUT + '/images/' + out_img)
    else: out_img = ''
    n = collections.Counter(); no = 0
    for l in d['lines']:
        o, t = nfc(l.get('orig')), nfc(l.get('text'))
        st = 'removed' if l.get('removed') else 'added' if l.get('added') else ('corrected' if o != t else 'unchanged')
        n[st] += 1
        if st == 'removed': no_s = ''
        else: no += 1; no_s = no
        lw.writerow([pid, no_s, '' if l.get('added') else o, '' if l.get('removed') else t, st, json.dumps(l['ty'], ensure_ascii=False) if l.get('ty') else ''])
    chk = d.get('spChecked', True) is not False and bool(d.get('spaced'))
    pw.writerow([pid, nfc(d.get('src')), source_url(d), d.get('page', ''), nfc(d.get('side')), edition(d), out_img and 'images/' + out_img,
                 d.get('W', ''), d.get('H', ''), no, n['corrected'], n['added'], n['removed'], nfc(d.get('spaced')) if chk else '', 'yes' if chk else 'no',
                 nfc(d.get('note')), nfc(d.get('by')).strip(), str(d.get('receivedAt', ''))[:10], nfc(d.get('model'))])
    stat.update(n); who[nfc(d.get('by')).strip()] += 1; byed[edition(d)] += 1
P.close(); L.close()
print('행', dict(stat), '/ 판본별 면', dict(byed), '/ 기여자별 면', dict(who))
print('작품', len({nfc(d.get('src')) for d in pages}), '종')

# 4) 열 설명서(README.md). Zenodo에 올릴 때 함께 올린다
n_works = len({nfc(d.get('src')) for d in pages})
readme = f"""# 한글 고소설 자동 판독기 고쳐 보낸 면 자료집 (Corrected Pages from the Korean Old Novel Reader)

한글 고소설 자동 판독기(https://kangeunkim9.github.io/bangakbon-reader/)가 읽은 판독문을
연구자가 원문 사진과 대조해 고친 결과입니다. 면 사진, 판독기가 처음 읽은 글, 사람이 고친 글을
행 단위로 짝지어 담았습니다.

- 만든 곳: 성균관대학교 국어국문학과 고전소설 연구실
- 이용 조건: CC BY 4.0 (출처를 밝히면 누구나 어떤 목적으로든 쓸 수 있습니다)
- 규모: {len(pages)}면, {n_works}종, 행 {sum(stat.values())}개 (고친 행 {stat['corrected']}, 더한 행 {stat['added']}, 지운 행 {stat['removed']})
- 기여자: {', '.join(f'{k}({v}면)' for k, v in who.most_common())}

## 넣은 것과 뺀 것
- 판독기에서 이름을 적고 학습용으로 보낸 면만 넣었습니다. 이름 없이 보낸 면은 넣지 않았습니다.
- 판독기 성능을 재는 검증용 작품과 같은 판의 면은 뺐습니다.
- 같은 면을 여러 번 보냈으면 가장 나중 것만 넣었습니다.
- 면 사진은 위키미디어 공용 등 원 소장처가 공개한 사진에서 판독기가 잘라 낸 것입니다. 원본 사진의 권리와 출처는 `source_url`의 원 파일 쪽 설명을 따릅니다.

## 판독 규칙
원문 표기 그대로, 띄어쓰기 없이, 판본 한 행을 한 줄로 적었습니다. 못 읽는 글자는 □, 반복 부호는 〃,
필사본 본문 사이의 협주(두 줄 잔글씨)는 〔 〕로 묶고 오른쪽 줄 다음 왼쪽 줄 순서로 적었습니다.

## pages.csv (면마다 한 줄)
| 열 | 뜻 |
|---|---|
| page_id | 면 번호(p0001…). lines.csv, images/와 이어집니다 |
| title | 판독기에 넣은 자료 이름(작품명·소장 번호 등) |
| source_url | 원 사진이 있는 위키미디어 공용 파일 쪽 주소(있을 때) |
| page, side | 자료 안의 쪽 번호와 면(오른쪽·왼쪽). 한 면만 찍힌 사진이면 side가 비어 있습니다 |
| edition | 판독할 때 고른 판본(경판본·완판본·필사본). 2026년 12월 8일 전에 보낸 면은 경판본과 완판본을 가리지 않고 방각본으로 적었습니다 |
| image | 면 사진 파일 |
| width, height | 사진 크기(화소) |
| n_lines | 고친 뒤의 행 수 |
| n_corrected, n_added, n_removed | 고친 행, 사람이 더한 행, 사람이 지운 행 수 |
| spaced_text | 사람이 확인한 띄어쓴 글(확인하지 않은 면은 비어 있음) |
| spacing_checked | 띄어쓴 글을 사람이 확인했는지(yes/no) |
| note | 보낸 사람이 남긴 메모 |
| contributor | 고친 사람 |
| received_at | 받은 날(UTC) |
| model | 판독에 쓴 판독 모델 |

## lines.csv (행마다 한 줄)
| 열 | 뜻 |
|---|---|
| page_id | pages.csv의 면 번호 |
| line_no | 고친 뒤의 행 순서(1부터, 오른쪽 행부터). 지운 행은 비어 있습니다 |
| ocr_text | 판독기가 처음 읽은 글(사람이 더한 행은 비어 있음) |
| corrected_text | 사람이 고친 글(지운 행은 비어 있음) |
| status | unchanged(그대로), corrected(고침), added(사람이 더함), removed(사람이 지움) |
| edit_types | 고친 곳마다 사람이 고른 오류 종류(JSON, 고르지 않았으면 빈칸) |

## 인용
김강은 외, 한글 고소설 자동 판독기 고쳐 보낸 면 자료집, 성균관대학교 국어국문학과 고전소설 연구실. (DOI는 Zenodo 게시 뒤 적습니다)
"""
open(OUT + '/README.md', 'w', encoding='utf-8').write(readme)
print('저장', OUT)
