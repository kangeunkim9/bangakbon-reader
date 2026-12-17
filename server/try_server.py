# 서버 판독을 올리고(deploy) 시간을 재 본다(Colab 셀에서). 처음 한 번은 `modal token new`로 계정 승인이 되어 있어야 한다.
#   exec(__import__('requests').get('https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/server/try_server.py').text)
# 고를 것(셀에서 먼저 정하면 바뀜): TS_GPU='cpu' 또는 'T4', TS_DEPLOY=True/False, TS_REV='main'(올릴 코드의 커밋)
import os, subprocess, time, base64, requests, numpy as np
g = globals()
GPU, DEPLOY, REV = g.get('TS_GPU', 'cpu'), g.get('TS_DEPLOY', True), g.get('TS_REV', 'main')
U = 'https://kangeunkim9--bangakbon-reader-reader-web.us-east.modal.run'
if DEPLOY:
    subprocess.run(f'curl -sL -o modal_app.py https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/{REV}/server/modal_app.py', shell=True)
    r = subprocess.run(['modal', 'deploy', 'modal_app.py'], capture_output=True, text=True, env={**os.environ, 'COLUMNS': '200', 'TERM': 'dumb', 'BK_GPU': GPU})
    print('\n'.join((r.stdout + r.stderr).splitlines()[-6:]))
for k in range(2):
    t = time.time()
    try: print('깨우기' if k == 0 else '다시', requests.get(U + '/', timeout=240).text, round(time.time() - t, 1), '초')
    except Exception as e: print('실패', e, round(time.time() - t, 1), '초')
TAG = requests.get(U + '/', timeout=240).json().get('model', 'p11')   # 서버에 올라간 모델 이름
rng = np.random.default_rng(0); lines = []
for W in [1088, 1120, 1056, 1152, 1024] * 3:   # 한 면에 열다섯 행쯤
    a = np.full((48, W), 255, np.uint8); a[10:38, :W - 40] = rng.integers(0, 255, (28, W - 40)); lines.append({'w': W, 'd': base64.b64encode(a.tobytes()).decode()})
for k in range(3):
    t = time.time(); j = requests.post(U + '/run', json={'model': TAG, 'lines': lines}, timeout=240).json()
    print(f'한 면(15행) {time.time() - t:.2f}초, 그중 서버 계산 {j.get("ms")}ms, 돌려받은 양 {len(str(j)) // 1024}KB')
print('끝')
