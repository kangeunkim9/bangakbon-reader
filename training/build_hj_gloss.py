# 한자 병기 사전(web/hj_dict.json)에 있는 한자어마다 우리말샘 뜻풀이를 받아 web/hj_gloss.json 재료를 만든다(Colab).
# 쓰는 법(셀): GL_TEST=True; exec(requests.get(RAW + 'training/build_hj_gloss.py').text)   → 몇 개만 물어 답 모양 확인
#              GL_TEST=False; exec(...)   → 전부(중간에 끊겨도 드라이브에 받은 만큼 남고, 다시 돌리면 이어서 받음)
# 인증키는 Colab 보안 비밀 OPENDICT_KEY에서 읽는다(코드·저장소에 넣지 않음).
# 우리말샘 오픈 API: 찾을 대상 '원어'(target=2), 일치 검색. 뜻풀이는 CC BY-SA 2.0 KR(출처: 국립국어원 우리말샘).
import os, json, time, requests, concurrent.futures as cf
from google.colab import userdata
KEY = userdata.get('OPENDICT_KEY')
ROOT = '/content/drive/MyDrive/방각본_판독기'
OUT = ROOT + '/기록/hj_gloss_raw.json'
GL_TEST = globals().get('GL_TEST', True); GL_WORKERS = globals().get('GL_WORKERS', 6)
D = requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/web/hj_dict.json', timeout=60).json()
W = set(D['a'].values())
for v in D['c'].values(): W.update(v)
W = sorted(w for w in W if 2 <= len(w) <= 12)
print('한자어', len(W), flush=True)

def ask(h):
    p = {'key': KEY, 'q': h, 'req_type': 'json', 'advanced': 'y', 'target': 2, 'method': 'exact', 'num': 20}
    for t in range(3):
        try:
            r = requests.get('https://opendict.korean.go.kr/api/search', params=p, timeout=30)
            if r.status_code == 200:
                j = r.json()
                if 'error' in j: return ('ERR', j['error'])
                return ('OK', j)
        except Exception as ex: last = str(ex)
        time.sleep(2 + 3 * t)
    return ('ERR', 'network')

def pick(h, j):
    """답에서 원어가 h와 똑같은 뜻풀이만 고른다. [(표제어, 뜻풀이, 구분)]"""
    out = []
    for it in (j.get('channel', {}).get('item') or []):
        w = it.get('word', '')
        for s in (it.get('sense') or []):
            o = (s.get('origin') or '').replace('-', '').replace('^', '')
            if o and o != h: continue
            d = (s.get('definition') or '').strip()
            if d: out.append([w.replace('-', '').replace('^', ''), d, s.get('type', '')])
    return out

if GL_TEST:
    for h in ['天子', '夫人', '丞相', '小姐', '元帥']:
        st, j = ask(h); print(h, st)
        print(json.dumps(j, ensure_ascii=False)[:1200] if st == 'ERR' else json.dumps(pick(h, j), ensure_ascii=False)[:600])
        if st == 'OK' and h == '天子': print('원래 답 일부:', json.dumps(j, ensure_ascii=False)[:1500])
else:
    G = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [h for h in W if h not in G]; print('남은 것', len(todo), flush=True)
    t0 = time.time(); n = 0; errs = 0; stop = False
    with cf.ThreadPoolExecutor(GL_WORKERS) as ex:
        for i in range(0, len(todo), 300):
            batch = todo[i:i + 300]
            for h, (st, j) in zip(batch, ex.map(ask, batch)):
                if st == 'OK': G[h] = pick(h, j); n += 1
                else:
                    errs += 1
                    if errs <= 5: print('오류', h, str(j)[:200], flush=True)
                    if 'limit' in str(j).lower() or '초과' in str(j): stop = True
            json.dump(G, open(OUT, 'w'), ensure_ascii=False)
            print(f'{len(G)}/{len(W)}  뜻 있음 {sum(1 for v in G.values() if v)}  오류 {errs}  {int(time.time() - t0)}초', flush=True)
            if stop: print('하루 호출 한도에 걸린 것 같아요. 내일 다시 돌리면 이어서 받아요.'); break
    print('저장', OUT)
