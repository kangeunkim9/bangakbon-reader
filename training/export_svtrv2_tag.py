# 필사본 학습판(SV_TAG, 기본 p4)을 언어 모델 보정까지 붙여 금향졍긔로 재고, 브라우저용 ONNX 조각을 만든다(Colab).
# export_svtrv2_p1.py와 같은 일을 모델 이름만 바꿔서 한다. 결과: 1_모델/web_svtrv2_<TAG>/model_vsvtr<TAG>_N.wasm
import os, requests
TAG = globals().get('SV_TAG', 'p4')
RAWG = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/'
src = requests.get(RAWG + 'training/eval_lm_svtrv2.py', timeout=60).text
src = src.replace("from google.colab import drive; drive.mount('/content/drive')", "pass")
src = src.replace("/result_lm_svtrv2.json'", f"/result_lm_svtrv2_{TAG}.json'").replace("/web_svtrv2'", f"/web_svtrv2_{TAG}'")
assert f"web_svtrv2_{TAG}" in src and f"result_lm_svtrv2_{TAG}" in src
G = {'__name__': '__main__', 'SV_MODEL': f'/content/drive/MyDrive/방각본_판독기/1_모델/svtrv2_model_{TAG}.pt'}
exec(src, G)
OUTD = f'/content/drive/MyDrive/방각본_판독기/1_모델/web_svtrv2_{TAG}'
b = open(OUTD + '/svtrv2.onnx', 'rb').read(); S = 9000000
for i in range(0, len(b), S): open(f'{OUTD}/model_vsvtr{TAG}_{i // S}.wasm', 'wb').write(b[i:i + S])
print('조각', (len(b) + S - 1) // S, '개 ->', OUTD)
