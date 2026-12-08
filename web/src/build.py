# web/index.html(GitHub Pages 공개판)을 만든다.  python3 build.py
# 예시 면(sample.jpg)의 행 경계와 판독 결과는 sample_out.json에 미리 넣어 둔 것을 쓴다.
import json, os
H = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(f'{H}/sample_out.json', encoding='utf-8'))
# 학습 자료 받는 창구(Apps Script 웹 앱) 주소. inbox_url.txt에 한 줄로 둔다.
INBOX = open(f'{H}/inbox_url.txt').read().strip() if os.path.exists(f'{H}/inbox_url.txt') else ''
src = open(f'{H}/page.src.html', encoding='utf-8').read()
eng = open(f'{H}/engine.js', encoding='utf-8').read()
S = {'name':'뉴효공션ᄒᆡᆼ녹 권3','title':'뉴효공션ᄒᆡᆼ녹 권3(필사본, 국립중앙도서관 소장) 3쪽 · 사람이 검수한 판독문','no':3,'W':1500,'H':2377,
     't':J['t'],'bt':J['bt'],'cols':J['cols'],'lines':J.get('beam') or J['greedy'], 'sp':J.get('sp')}   # 예시 면은 사람이 검수한 판독문과 띄어쓰기(beam). greedy는 판독기가 읽은 그대로(시험용)
import hashlib, glob as _g
# 사이트 파일마다 내용 표(앞 8자리)를 넣어, 판독기가 브라우저에 오래 둔 파일 가운데 바뀐 것만 새로 받게 한다
ASSETV = {os.path.basename(p): hashlib.sha1(open(p,'rb').read()).hexdigest()[:8] for p in sorted(_g.glob(f'{H}/../*.wasm') + _g.glob(f'{H}/../charset_*.json') + _g.glob(f'{H}/../spacer_vocab.json')) if not os.path.basename(p).startswith('ort-')}
src = src.replace('/*ASSETV*/{}', json.dumps(ASSETV))
gh = (src.replace('/*ENGINE*/', eng).replace('/*SAMPLE*/', json.dumps(S, ensure_ascii=False))
         .replace("  github: false,", "  github: true,")
         .replace("inbox: ''", "inbox: " + json.dumps(INBOX)))
assert "lm: 'lm7.gz.wasm'," in gh and "github: true" in gh
SK = ('<!doctype html><html lang="ko"><head><meta charset="utf-8">'
      '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
      '<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}'
      'body{margin:0;font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>'
      '<script data-goatcounter="https://kangeunkim9.goatcounter.com/count" async src="//gc.zgo.at/count.js"></script>'
      '</head><body>')
open(f'{H}/../index.html', 'w', encoding='utf-8').write(SK + gh + '</body></html>\n')
print('web/index.html', len(gh))
# 함께 고친 사람들 페이지
assert INBOX, 'inbox_url.txt가 없습니다'
open(f'{H}/../contributors.html', 'w', encoding='utf-8').write(open(f'{H}/contributors.src.html', encoding='utf-8').read().replace('__INBOX__', INBOX))
print('web/contributors.html')
# 한자 자동 병기 쪽 (판독기의 띄어쓴 글을 새 창에서 받는다)
open(f'{H}/../hanja.html', 'w', encoding='utf-8').write(open(f'{H}/hanja.src.html', encoding='utf-8').read())
print('web/hanja.html')
# 미리 판독한 책 목록 (Colab 대량 판독 결과 .json을 web/pre에 넣으면 '고칠 면 하나 받기'가 엔진 없이 바로 띄운다)
import glob, re
P = f'{H}/../pre'
if os.path.isdir(P):
    books, model = {}, ''
    for f in sorted(glob.glob(P + '/*.json')):
        if f.endswith('/index.json'): continue
        d = json.load(open(f, encoding='utf-8'))
        books[os.path.basename(f)[:-5]] = {'pages': len({q['no'] for q in d['pages']}), 'ok': sum(q['status'] == 'ok' for q in d['pages'])}
        m = re.search(r'v(\d+)', d.get('model', '')); model = (m.group(1) + '차') if m else d.get('model', '')
    json.dump({'model': model, 'books': books}, open(P + '/index.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
    print('web/pre/index.json', len(books), '권')
