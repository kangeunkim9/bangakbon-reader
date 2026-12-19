# 검증 작품 정답에 전사자가 끼워 넣은 실록 번역문(《광해 …》 … 【원전】 32집 186면)을 빼는 셀(Colab).
# 쓰는 법: GS_WORK='110'; GS_DRY=True; exec(requests.get(RAW + 'training/probes/gt_strip_notes.py').text)   ← 먼저 미리 보기
#          GS_DRY=False 로 다시 돌리면 고친다. 원본은 '8_검증용_작품/_정답_원본_<날짜>/'에 같은 폴더 구조로 복사해 둔다.
# 지울 덩어리 안에 면 표시(<3-a> 등)나 옛한글(옛 한컴 코드)이 있으면 지우지 않고 알려 준다(원문을 잘못 지우지 않게).
import os, re, glob, shutil, datetime, unicodedata
nfc = lambda s: unicodedata.normalize('NFC', s)
ROOT = '/content/drive/MyDrive/고소설_판독기'; VD = glob.glob(ROOT + '/8_*')[0]
GS_WORK = globals().get('GS_WORK', '110'); DRY = globals().get('GS_DRY', True)
PAT = re.compile(r'《[^《]*?【원전】\s*\d+집\s*\d+면', re.S)
work = [d for d in glob.glob(VD + '/*/*') if os.path.isdir(d) and re.match(rf'{GS_WORK}\.\s', nfc(os.path.basename(d)))][0]
BK = VD + f'/_정답_원본_{datetime.date.today()}'
for f in sorted(os.listdir(work)):
    if not f.lower().endswith('.txt') or not nfc(f).startswith('정답'): continue
    p = os.path.join(work, f); b = open(p, 'rb').read()
    enc = 'utf-16' if b[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig' if b[:3] == b'\xef\xbb\xbf' else 'utf-8'
    t = b.decode(enc); segs = list(PAT.finditer(t)); bad = [m for m in segs if re.search(r'<\d+-[ab]>|[-]', m.group())]
    print(nfc(f), '| 실록 번역문 덩어리', len(segs), '개,', sum(len(m.group()) for m in segs), '글자 | 옛한글·면 표시가 섞여 건너뛸 것', len(bad))
    for m in segs[:3]: print('   예:', repr(m.group()[:40]), '…', repr(m.group()[-25:]))
    out = t
    for m in reversed(segs):
        if m in bad: continue
        out = out[:m.start()] + out[m.end():]
    left = len(re.findall('【원전】|《', out)); print('   남은 【원전】·《 표시', left)
    if not DRY and out != t:
        dst = os.path.join(BK, os.path.relpath(p, VD)); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst): shutil.copy2(p, dst)
        open(p, 'w', encoding='utf-16' if enc == 'utf-16' else enc, newline='').write(out); print('   고침. 원본:', dst)
