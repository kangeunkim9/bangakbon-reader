# '보완 필요' 폴더에서 원문(사진·PDF)이 들어 있는 작품을 모두 찾아, 원문이 정답 전체를 덮는지 cover_check.py로 확인한다(Colab).
# 옮기지는 않는다. 결과를 보고 사람이 정한 뒤 옮긴다.
# 쓰는 법: exec(requests.get(RAW + 'training/cover_pending.py').text)
import os, re, glob, unicodedata, requests
nfc = lambda s: unicodedata.normalize('NFC', s)
V = glob.glob('/content/drive/MyDrive/*/8_*')[0]
BW = [d for d in glob.glob(V + '/*') if nfc(os.path.basename(d)) == '보완 필요'][0]
nums = []
for w in sorted(glob.glob(BW + '/*')):
    m = re.match(r'(\d+)\.\s', nfc(os.path.basename(w)))
    if not (m and os.path.isdir(w)): continue
    has = any(f.lower().endswith(('.pdf', '.jpg', '.jpeg', '.png', '.tif', '.tiff')) for dp, dn, fn in os.walk(w) for f in fn)
    if has: nums.append(int(m.group(1)))
nums.sort(); print('원문이 있는 작품', len(nums), nums, flush=True)
CC_NUMS = nums; CC_PAGES = globals().get('CC_PAGES', 8)
exec(requests.get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/training/cover_check.py', timeout=60).text)
