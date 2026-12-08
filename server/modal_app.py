# 서버 판독(Modal). 판독기가 브라우저에서 행을 나눠 잘라 낸 '행 그림'만 받아 판독 모델(SVTRv2)로 읽고,
# 글자별 점수(logits)를 돌려준다. 받은 그림은 메모리에서만 쓰고 어디에도 저장하지 않는다.
# 언어 모델 보정, 띄어쓰기, 경판본·완판본의 행 나누기는 브라우저가 한다. 서버는 '글자 읽기'와 필사본의 '행 찾기'(800×800 흑백 그림)를 맡는다.
#
# 올리기(Colab 셀에서):
#   !pip -q install modal
#   !modal token new          # 나오는 주소를 눌러 Modal 계정으로 승인(처음 한 번)
#   !curl -sLO https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/server/modal_app.py
#   !modal deploy modal_app.py
# 올라가면 https://<계정>--bangakbon-reader-reader-web.modal.run 같은 주소가 나온다. 그 주소를 web/src/page.src.html의 CFG.serverUrl에 넣는다.
#
# 모델을 바꾸면(새로 학습해 사이트 조각 web/model_vsvtr<판>_*.wasm을 바꾼 뒤) MODEL_TAG와 N_PARTS를 맞추고 다시 deploy 한다.
import os, modal

MODEL_TAG = 'p7'          # 사이트 판독 모델과 같아야 한다(page.src.html의 MSV)
N_PARTS = 9
LAYOUT_PARTS = 5          # 필사본 행 찾기 모델(NDLOCR-Lite DEIMv2, web/ndl_layout_*.wasm)
REPO_RAW = 'https://raw.githubusercontent.com/kangeunkim9/bangakbon-reader/main/web/'
ORIGINS = ['https://kangeunkim9.github.io', 'http://localhost:8777', 'http://localhost:8000']
MAX_LINES, MAX_W = 80, 1280
GPU = os.environ.get('BK_GPU', 'T4')   # 'cpu'로 올리면 그래픽 카드 없이 CPU 4개로 읽는다(Modal에 결제 수단을 넣기 전에도 됨)

parts = ' '.join(f'{REPO_RAW}model_vsvtr{MODEL_TAG}_{i}.wasm' for i in range(N_PARTS))
lparts = ' '.join(f'{REPO_RAW}ndl_layout_{i}.wasm' for i in range(LAYOUT_PARTS))
if GPU == 'cpu':   # CPU만 쓸 때는 가벼운 바탕과 CPU용 onnxruntime(그래픽 카드용 판은 그래픽 카드 없는 곳에서 죽는다)
    base = modal.Image.debian_slim(python_version='3.11').apt_install('curl').pip_install('onnxruntime==1.20.1', 'numpy<2', 'fastapi[standard]==0.115.6')
else:
    base = (modal.Image.from_registry('nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04', add_python='3.11')
            .apt_install('curl').pip_install('onnxruntime-gpu==1.20.2', 'numpy<2', 'fastapi[standard]==0.115.6'))
image = (base.env({'BK_GPU': GPU})   # 서버 안에서도 같은 설정을 보게
         .run_commands(f'mkdir -p /model && cd /model && for u in {parts}; do curl -sfL "$u" >> svtr.onnx; done && for u in {lparts}; do curl -sfL "$u" >> layout.onnx; done && ls -la /model'))

app = modal.App('bangakbon-reader', image=image)


@app.cls(**({'cpu': 4.0} if GPU == 'cpu' else {'gpu': GPU}), scaledown_window=180, max_containers=4, timeout=120)
@modal.concurrent(max_inputs=8)
class Reader:
    @modal.enter()
    def load(self):
        import onnxruntime as ort, numpy as np
        self.np = np
        prov = ['CPUExecutionProvider'] if GPU == 'cpu' else ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.sess = ort.InferenceSession('/model/svtr.onnx', providers=prov)
        self.lay = ort.InferenceSession('/model/layout.onnx', providers=prov)
        self.ep = self.sess.get_providers()[0]
        x = np.ones((1, 3, 48, 640), np.float32); self.sess.run(None, {'x': x})   # 첫 실행 준비(데우기)
        self.lay.run(None, {'images': np.zeros((1, 3, 800, 800), np.float32), 'orig_target_sizes': np.array([[800, 800]], np.int64)})

    @modal.asgi_app()
    def web(self):
        import base64, time
        from fastapi import FastAPI, Request, HTTPException
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.middleware.gzip import GZipMiddleware
        np = self.np
        api = FastAPI()
        api.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=['POST', 'GET'], allow_headers=['content-type', 'x-body-gzip'])
        api.add_middleware(GZipMiddleware, minimum_size=1000)

        @api.get('/')
        def info():
            return {'model': MODEL_TAG, 'ep': self.ep}

        @api.post('/run')
        async def run(req: Request):
            # 받는 꼴: {"model":"p7","lines":[{"w":너비,"d":"base64(높이48×너비 uint8, 0=먹 255=바탕)"}...]}
            # 돌려주는 꼴: {"model":"p7","out":[{"T":..,"C":..,"y":"base64(float16 T×C)"}...],"ms":..}
            origin = req.headers.get('origin', '')
            if origin and origin not in ORIGINS: raise HTTPException(403, 'origin')
            raw = await req.body()
            if req.headers.get('x-body-gzip') == '1':   # 브라우저가 줄여 보낸 것(행 그림은 흰 바탕이 많아 많이 줄어든다)
                import gzip; raw = gzip.decompress(raw)
            import json as _json; j = _json.loads(raw)
            if j.get('model') != MODEL_TAG: raise HTTPException(409, f'server model is {MODEL_TAG}')
            lines = j.get('lines') or []
            if not lines or len(lines) > MAX_LINES: raise HTTPException(400, 'lines')
            t0 = time.time(); out = []
            for ln in lines:
                w = int(ln['w'])
                if w <= 0 or w > MAX_W or w % 32: raise HTTPException(400, 'width')
                a = np.frombuffer(base64.b64decode(ln['d']), np.uint8)
                if a.size != 48 * w: raise HTTPException(400, 'size')
                x = a.reshape(48, w).astype(np.float32) / 127.5 - 1.0   # 브라우저 engine.js toInput과 같은 값(-1~1, 바탕 +1)
                x = np.broadcast_to(x, (1, 3, 48, w)).copy()
                y = self.sess.run(None, {'x': x})[0][0]                  # 한 줄씩 읽는다(여러 줄을 덧대어 한꺼번에 읽으면 결과가 조금 달라진다)
                y = y - y.max(1, keepdims=True); y = y - np.log(np.exp(y).sum(1, keepdims=True))   # 로그 확률로 바꾸고
                y = np.maximum(y, -16.0)                                   # 아주 낮은 값은 한 값으로 모아 돌려받는 양을 줄인다(판독 결과에는 영향 없음)
                out.append({'T': int(y.shape[0]), 'C': int(y.shape[1]), 'y': base64.b64encode(y.astype(np.float16).tobytes()).decode()})
            return {'model': MODEL_TAG, 'out': out, 'ms': round((time.time() - t0) * 1000)}

        @api.post('/layout')
        async def layout(req: Request):
            # 필사본 행 찾기. 받는 꼴: {"model":"ndl","w":800,"h":800,"d":"base64(800×800 uint8 흑백)"}
            # 돌려주는 꼴: 모델이 낸 그대로 {"labels":[..],"boxes":[x0,y0,x1,y1,...],"scores":[..]} (거르기는 브라우저가 한다)
            origin = req.headers.get('origin', '')
            if origin and origin not in ORIGINS: raise HTTPException(403, 'origin')
            raw = await req.body()
            if req.headers.get('x-body-gzip') == '1':
                import gzip; raw = gzip.decompress(raw)
            import json as _json; j = _json.loads(raw)
            if j.get('model') != 'ndl' or int(j.get('w', 0)) != 800 or int(j.get('h', 0)) != 800: raise HTTPException(400, 'shape')
            a = np.frombuffer(base64.b64decode(j['d']), np.uint8)
            if a.size != 800 * 800: raise HTTPException(400, 'size')
            g = a.reshape(800, 800).astype(np.float32) / 255
            mean, sd = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # 브라우저 layoutBoxes와 같은 정규화
            x = np.stack([(g - mean[c]) / sd[c] for c in range(3)])[None].astype(np.float32)
            t0 = time.time()
            lab, box, sc = self.lay.run(['labels', 'boxes', 'scores'], {'images': x, 'orig_target_sizes': np.array([[800, 800]], np.int64)})
            return {'labels': lab.reshape(-1).astype(int).tolist(), 'boxes': box.reshape(-1).astype(float).tolist(),
                    'scores': sc.reshape(-1).astype(float).tolist(), 'ms': round((time.time() - t0) * 1000)}

        return api
