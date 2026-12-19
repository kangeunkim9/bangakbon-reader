# 2026-12-19 한 번 쓴 정리 코드(Colab, 드라이브 연결 뒤): 제목 없는 Colab 노트북에 이름 붙이기 + 방각본_판독기 폴더 목록 뽑기
#   TIDY_DO=False(기본)면 바꿀 목록만 보여 주고, True면 이름을 바꾼다. 지우는 일은 하지 않는다.
import os, unicodedata, collections
N = lambda s: unicodedata.normalize('NFC', s)
MY = '/content/drive/MyDrive'; CN = MY + '/Colab Notebooks'
# (폴더, 지금 이름, 크기(바이트, 같은 이름이 여럿일 때 가리려고), 새 이름)
REN = [
    (CN, 'Untitled14.ipynb', None, '판독기_시험_LLM한자병기_사전후보고르기_1219.ipynb'),
    (CN, 'Untitled10.ipynb', None, '판독기_시험_필사본오류·표기반영_서버재배포_1217.ipynb'),
    (CN, 'Untitled13.ipynb', None, '판독기_시험_DeepSeek한자병기_요청보내기_1214.ipynb'),
    (CN, 'Untitled12.ipynb', None, '판독기_Modal서버_배포_1213.ipynb'),
    (CN, 'Untitled8.ipynb', None, '판독기_시험_띄어쓰기모델비교_1210.ipynb'),
    (MY, 'Untitled0.ipynb', None, '판독기_KOHICO압축_훑어보기_1209.ipynb'),
    (CN, 'Untitled7.ipynb', None, '판독기_KOHICO_내려받기_1126.ipynb'),
    (CN, 'Untitled5.ipynb', None, '방한림전_영어번역_Gemini_2509.ipynb'),
    (CN, 'Untitled4.ipynb', None, '쌍천기봉_PDF_OCR_2508.ipynb'),
    (CN, 'Untitled3.ipynb', None, '국문장편감상사전8권_PDF_OCR_2508_가.ipynb'),
    (CN, 'Untitled2.ipynb', None, '국문장편감상사전8권_PDF_OCR_2508_나.ipynb'),
    (CN, 'Untitled0.ipynb', None, '국문장편감상사전3권_PDF_OCR_2508.ipynb'),
    (CN, 'Untitled1.ipynb', None, '강상월_PDF_OCR_2508.ipynb'),
    (CN, 'byt5_한자병기', None, '판독기_시험_ByT5한자병기_1204.ipynb'),
]
DO = globals().get('TIDY_DO', False)
print('== 노트북 이름 바꾸기', '(실제로 바꿈)' if DO else '(미리 보기)')
for d, old, size, new in REN:
    p = os.path.join(d, old); q = os.path.join(d, new)
    if not os.path.exists(p): print('  없음:', p); continue
    if os.path.exists(q): print('  이미 있음:', q); continue
    print(f'  {old} → {new}')
    if DO: os.rename(p, q)
print('\n== 비어 있는 노트북(지우지 않음, 목록만)')
for d in (CN, MY):
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p) and N(f).startswith('Untitled') and os.path.getsize(p) < 400: print('  ', p, os.path.getsize(p), 'B')

def walk(root, depth=2):
    out = []
    for dp, dn, fn in os.walk(root):
        lv = dp[len(root):].count(os.sep)
        if lv >= depth: dn[:] = [];
        size = sum(os.path.getsize(os.path.join(dp, f)) for f in fn if os.path.exists(os.path.join(dp, f)))
        out.append((lv, N(dp[len(root):] or '/'), len(fn), size, len(dn)))
    return out
print('\n== 방각본_판독기 폴더 (2단계까지: 파일 수, 크기, 하위 폴더 수)')
R = MY + '/방각본_판독기'
for lv, p, nf, sz, nd in walk(R, 2):
    print(f"{'  '*lv}{p}  파일 {nf}  {sz/1e6:.1f}MB  하위 {nd}")
print('\n== 방각본_판독기 맨 위 파일')
for f in sorted(os.listdir(R)):
    p = os.path.join(R, f)
    if os.path.isfile(p): print('  ', N(f), f'{os.path.getsize(p)/1e6:.1f}MB')
