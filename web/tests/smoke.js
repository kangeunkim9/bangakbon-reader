// 판독기를 고친 뒤 확인하는 기본 시험. web/ 폴더를 띄워 예시 면을 판독하고, 행 수와 첫 행을 찍는다.
//   cd web/src && python3 build.py && cd ../tests && node smoke.js
// 필요한 것: Node, playwright(크로미움). ONNX Runtime은 CDN에서 받는다. 인터넷이 막힌 곳에서는
//   ORT_DIR=<onnxruntime-web의 dist 폴더> node smoke.js  로 내 컴퓨터의 파일을 쓴다.
// 필사본은 pilsatest.js, 옛한글 자판은 imetest.js, 예시 면이 미리 넣어 둔 결과와 같은지는 ghtest.js.
const {chromium}=require('playwright'); const http=require('http'), fs=require('fs'), path=require('path');
const ROOT=path.join(__dirname,'..'), ORT=process.env.ORT_DIR, PORT=+process.env.PORT||8777;
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.wasm':'application/wasm','.json':'application/json','.jpg':'image/jpeg','.pdf':'application/pdf','.woff2':'font/woff2'};
const srv=http.createServer((q,r)=>{ let u=decodeURIComponent(q.url.split('?')[0]); if(u.endsWith('/')) u+='index.html'; const f=path.join(ROOT,u);
  if(!f.startsWith(ROOT)||!fs.existsSync(f)){ r.writeHead(404); return r.end(); } r.writeHead(200,{'content-type':types[path.extname(f)]||'application/octet-stream'}); fs.createReadStream(f).pipe(r); });
srv.listen(PORT, async()=>{
  let ok=false; const b=await chromium.launch();
  try {
    const p=await b.newPage({viewport:{width:1300,height:900}}); const errs=[];
    p.on('pageerror',e=>errs.push(e.message));
    if (ORT) await p.route(/cdn\.jsdelivr\.net\/npm\/onnxruntime-web@[^/]+\/dist\/(.*)$/, r=>{ const f=path.join(ORT, r.request().url().split('/dist/')[1].split('?')[0]); fs.existsSync(f)? r.fulfill({path:f, contentType:f.endsWith('.wasm')?'application/wasm':'text/javascript'}) : r.abort(); });
    await p.route(/goatcounter|gc\.zgo|script\.google/, r=>r.abort());   // 방문 집계·학습 자료 창구는 부르지 않는다
    await p.goto(`http://localhost:${PORT}/`); await p.waitForTimeout(1500);
    await p.click('#trySample');
    await p.waitForFunction(()=>state.running, null, {timeout:60000});   // 서버가 안 깨어 있으면 미리 읽어 둔 결과를 먼저 보여 주므로, 실제 판독이 시작될 때까지 기다린다
    await p.waitForFunction(()=>!state.running && state.pages.length && state.pages[0].lines.length, null, {timeout:300000});
    const R=await p.evaluate(()=>({title:document.title, msg:$('msg').textContent, n:state.pages[0].lines.length, l0:state.pages[0].lines[0].text, model:state.pages[0].model||''}));
    console.log(JSON.stringify(R,null,1)); if (errs.length) console.log('페이지 오류:', errs.slice(0,5));
    ok = R.n>=8 && R.l0.length>5 && !errs.length;
  } catch(e){ console.log('실패:', e.message); }
  console.log(ok ? '통과' : '실패'); await b.close(); srv.close(); process.exit(ok?0:1);
});
