# 폰 한자 병기 검토 목록을 새 병기 기준(2026-12-18, AGENTS.md)에 맞춰 다시 만든다.
# Colab에서: exec(requests.get(RAW + 'training/probes/hj_review_rebuild.py').text)
#   (드라이브를 붙이고, Colab 보안 비밀에 DEEPSEEK_KEY 또는 ANTHROPIC_KEY가 있어야 함)
# 하는 일
#   1) 드라이브 '기록/한자병기_검토_목록.json'의 표기마다 LLM에게 새 기준의 범주를 묻는다(문맥과 제안 한자를 함께 보냄).
#   2) 인명(자·호 포함)과 성씨(성씨+호칭 포함)로 분류된 표기는 목록에서 뺀다. 나머지는 사람이 판정하도록 그대로 둔다.
#   3) 예전 목록은 '한자병기_검토_목록_이전_<날짜>.json'으로 남기고, 표기별 분류는 '한자병기_검토_분류.json'에 둔다.
#      이미 판정한 결과 파일(한자병기_검토_결과*.json)은 건드리지 않는다. 뺀 표기의 판정은 그대로 남지만 검토 창에는 안 보인다.
import json, os, time, shutil, datetime, requests, concurrent.futures as cf
from google.colab import userdata

REC = '/content/drive/MyDrive/고소설_판독기/기록'
LST = REC + '/한자병기_검토_목록.json'
OUT_CLS = REC + '/한자병기_검토_분류.json'
CATS_ON = ['지명', '왕조·연호', '관직', '서명', '성어·고사', '제도·의례', '뜻 구별']
CATS_OFF = ['인명', '성씨', '호칭', '익숙한 관직', '쉬운 한자어', '우리말', '확정 어려움']
DROP = {'인명', '성씨'}

SYS = ('너는 조선 후기 한글 고소설 전사문의 한자 병기 기준을 적용하는 연구 보조자다.\n'
       '표기마다 본문 문맥에서의 쓰임을 보고 아래 범주 가운데 하나를 고른다.\n'
       '다는 범주: 지명(지명·나라 이름), 왕조·연호, 관직(역사적·제도적 뜻이 있는 관직명), 서명(문헌명·작품명), '
       '성어·고사(사자성어·관용적 한자 표현·고사·전고), 제도·의례(역사적 제도와 의례를 나타내는 어려운 말), '
       '뜻 구별(소리가 같은 다른 말과 헷갈려 한자를 달아야 뜻이 분명해지는 말).\n'
       '달지 않는 범주: 인명(성과 이름, 자, 호, 작품 속 인물 이름), 성씨(단독 성씨, 뉴공·니부인 같은 성씨+호칭), '
       '호칭(부인·쇼져·공ᄌᆞ 같은 인물 호칭), 익숙한 관직(승샹·장군 같은 익숙한 관직명·직함), '
       '쉬운 한자어(부모·혼인·은혜 같은 쉬운 말, 관용적 뜻이 없는 한자어 나열), 우리말(고유어·조사·어미가 섞인 것), '
       '확정 어려움(문맥을 보아도 한자를 정하기 어려움).\n'
       '송·명 같은 한 글자 나라 이름이 성씨로 쓰였으면 성씨다.\n'
       '답은 JSON 하나만: {"번호": "범주", ...}')


def keys():
    ks = {}
    for nm, sec in (('deepseek', 'DEEPSEEK_KEY'), ('claude', 'ANTHROPIC_KEY')):
        try:
            v = userdata.get(sec)
            if v: ks[nm] = v
        except Exception:
            pass
    return ks


KEYS = keys()
assert KEYS, 'Colab 보안 비밀에 DEEPSEEK_KEY 또는 ANTHROPIC_KEY가 없어요'


def ask(prompt):
    if 'deepseek' in KEYS:
        r = requests.post('https://api.deepseek.com/chat/completions', timeout=180, headers={'Authorization': 'Bearer ' + KEYS['deepseek']},
                          json={'model': 'deepseek-chat', 'temperature': 0, 'max_tokens': 4000, 'response_format': {'type': 'json_object'},
                                'messages': [{'role': 'system', 'content': SYS}, {'role': 'user', 'content': prompt}]})
        r.raise_for_status(); return r.json()['choices'][0]['message']['content']
    r = requests.post('https://api.anthropic.com/v1/messages', timeout=180,
                      headers={'x-api-key': KEYS['claude'], 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
                      json={'model': 'claude-sonnet-5-5', 'max_tokens': 4000, 'system': SYS, 'messages': [{'role': 'user', 'content': prompt}]})
    r.raise_for_status(); return ''.join(c.get('text', '') for c in r.json()['content'])


def batch(items):
    lines = [f'{i}\t{it["form"]}\t{(it.get("sugg") or [""])[0]}\t{it.get("ctx", "")[:120]}' for i, it in enumerate(items)]
    prompt = '번호\t표기\t제안 한자\t문맥\n' + '\n'.join(lines)
    for t in range(3):
        try:
            txt = ask(prompt); s = txt[txt.index('{'):txt.rindex('}') + 1]; d = json.loads(s)
            return {items[int(k)]['id']: v for k, v in d.items() if str(k).isdigit() and int(k) < len(items)}
        except Exception as e:
            err = e; time.sleep(2 * (t + 1))
    print('  한 묶음 실패:', err); return {}


items = json.load(open(LST, encoding='utf-8'))
print('예전 목록', len(items), '개')
cls = json.load(open(OUT_CLS, encoding='utf-8')) if os.path.exists(OUT_CLS) else {}
todo = [it for it in items if it['id'] not in cls]
chunks = [todo[i:i + 40] for i in range(0, len(todo), 40)]
with cf.ThreadPoolExecutor(4) as ex:
    for n, r in enumerate(ex.map(batch, chunks), 1):
        cls.update(r)
        if n % 5 == 0: print(f'  {n}/{len(chunks)} 묶음'); json.dump(cls, open(OUT_CLS, 'w', encoding='utf-8'), ensure_ascii=False)
json.dump(cls, open(OUT_CLS, 'w', encoding='utf-8'), ensure_ascii=False)

miss = [it for it in items if it['id'] not in cls]
if miss: print('분류 못 한 표기', len(miss), '개는 목록에 남김')
keep = [it for it in items if cls.get(it['id']) not in DROP]
bak = REC + '/한자병기_검토_목록_이전_' + datetime.date.today().strftime('%m%d') + '.json'
if not os.path.exists(bak): shutil.copy(LST, bak)
json.dump(keep, open(LST, 'w', encoding='utf-8'), ensure_ascii=False)

import collections, glob
C = collections.Counter(cls.get(it['id'], '분류 못 함') for it in items)
print('범주별:', dict(C.most_common()))
print(f'새 목록 {len(keep)}개 (뺀 것 {len(items) - len(keep)}개), 예전 목록은 {os.path.basename(bak)}')
import unicodedata   # 드라이브 파일 이름이 NFD로 보일 때가 있어 glob 대신 이름을 NFC로 맞춰 찾는다
for f in sorted(REC + '/' + x for x in os.listdir(REC) if unicodedata.normalize('NFC', x).startswith('한자병기_검토_결과')):
    d = json.load(open(f, encoding='utf-8'))
    gone = sum(1 for k in d if cls.get(k) in DROP)
    clash = sum(1 for k, v in d.items() if v.get('c') == '단다' and cls.get(k) in ('호칭', '익숙한 관직', '쉬운 한자어'))
    print(f'  {unicodedata.normalize("NFC", os.path.basename(f))}: 판정 {len(d)}개, 목록에서 빠진 표기 판정 {gone}개, 새 기준으로는 안 달 범주인데 단다로 고른 것 {clash}개')
