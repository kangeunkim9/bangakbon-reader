# 검증 폴더(8_검증용_작품/완성본)의 작품을 학습용 폴더(2_학습용_행자료/작품_원문정답)로 옮긴다(Colab, 드라이브 연결 후).
# 쓰는 법: MV_NUMS = [10, 17, ...]; exec(requests.get(RAW + 'training/old/move_to_train.py').text)
# 옮긴 작품은 학습 코드가 더는 검증 작품으로 보지 않는다(검증 작품 판단은 8_ 폴더 안의 폴더 이름으로 한다).
import glob, os, re, shutil, unicodedata
N = lambda s: unicodedata.normalize('NFC', s)
R = '/content/drive/MyDrive/방각본_판독기'
V = [d for d in glob.glob(R + '/*') if N(os.path.basename(d)).startswith('8_')][0]
DONE = [d for d in glob.glob(V + '/*') if N(os.path.basename(d)) == '완성본'][0]
DST = [d for d in glob.glob(R + '/*') if N(os.path.basename(d)).startswith('2_')][0] + '/작품_원문정답'
for n in MV_NUMS:
    c = [d for d in glob.glob(DONE + '/*') if os.path.isdir(d) and re.match(rf'{n}\.\s', N(os.path.basename(d)))]
    if len(c) != 1: print(n, '못 찾음', c, flush=True); continue
    dst = os.path.join(DST, os.path.basename(c[0]))
    if os.path.exists(dst): print(n, '이미 있음', flush=True); continue
    shutil.move(c[0], dst); print('옮김', N(os.path.basename(dst)), flush=True)
