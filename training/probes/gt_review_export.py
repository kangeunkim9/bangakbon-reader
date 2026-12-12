# 정답 검토를 폰에서도 하려고, 검토할 자리의 행 그림과 목록을 드라이브에 뽑아 둔다(Colab).
# 뽑은 것은 Google Apps Script 웹 앱(training/review_app/)이 읽어 폰 화면에 보여 준다. 그림과 정답은 드라이브 안에만 있다.
# 쓰는 법(셀): GR_KIND='정답에 빠진 행'; exec(requests.get(RAW + 'training/probes/gt_review_export.py').text)
#   GR_KIND=None이면 모든 종류. 글자 의심은 수가 많으니 GR_WORKS=['6.']처럼 작품을 골라 뽑는 게 좋다.
# 결과: '8_검증용_작품/정답_검토_그림/<번호>.jpg'(찾은 행과 양옆 두 행씩), '8_검증용_작품/정답_검토_목록.json'
#   이미 뽑은 그림은 건너뛰고, 목록은 앞서 뽑은 것과 합친다. 고른 결과는 Colab 검토 창과 같은 '정답_검토_결과.json'에 쌓인다.
import hashlib, requests
GR_NOUI = True
exec(requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/probes/gt_review.py', timeout=60).text)
IMGD = VD + '/정답_검토_그림'; os.makedirs(IMGD, exist_ok=True)
LST = VD + '/정답_검토_목록.json'
OLD = {x['id']: x for x in (json.load(open(LST)) if os.path.exists(LST) else [])}
FIELDS = ('작품', '묶음', '면', '행(오른쪽부터)', '종류', '판독', '정답(그 자리)', '앞 행 정답', '정답(앞뒤 포함)', '정답 파일', '줄', '행 확신도', '표기 차이')
n_new = n_fail = 0
for i, r in enumerate(ITEMS):
    key = rid(r); iid = hashlib.sha1(key.encode()).hexdigest()[:16]; fn = f'{IMGD}/{iid}.jpg'
    if iid in OLD and os.path.exists(fn): continue
    k = int(r['행(오른쪽부터)']) - 1; now = ''
    try:
        im, crops = face_crops(nfc(r['작품']), r['묶음'], nfc(r['면']))
        if not (0 <= k < len(crops)): raise ValueError('행을 다시 찾지 못함')
        M = strip(crops, k); M.save(fn, 'JPEG', quality=80)
        with torch.no_grad():
            pr = EA['svm'](torch.from_numpy(EA['prep_s'](crops[k]))[None].to(DEV)).float()[0]
        now = EA['greedy'](torch.log(pr.clamp_min(1e-9)).cpu().numpy()); img_name = iid + '.jpg'
    except Exception as ex:
        img_name = ''; n_fail += 1; print('  그림을 못 뽑음:', r['작품'], r['면'], ex)
    OLD[iid] = {'id': iid, 'rid': key, 'img': img_name, '다시 읽음': now, **{f: str(r[f]) for f in FIELDS}}; n_new += 1
    if n_new % 20 == 0:
        print(f'  {i + 1}/{len(ITEMS)}', flush=True); json.dump(list(OLD.values()), open(LST, 'w'), ensure_ascii=False)
json.dump(list(OLD.values()), open(LST, 'w'), ensure_ascii=False)
print(f'새로 뽑은 자리 {n_new}개(그림 못 뽑은 것 {n_fail}개), 목록에 모두 {len(OLD)}개 →', LST)
