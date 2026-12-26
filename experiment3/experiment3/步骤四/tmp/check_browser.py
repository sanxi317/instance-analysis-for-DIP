import base64
import contextlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

import websocket

HERE = Path(__file__).resolve().parents[1]
chrome = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
with socket.socket() as s:
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]

profile_path = HERE/'tmp/edge_profile'
profile_path.mkdir(exist_ok=True)
with contextlib.nullcontext(str(profile_path)) as profile:
    proc = subprocess.Popen([str(chrome), '--headless=new', '--disable-gpu', '--no-first-run',
                             '--no-default-browser-check', '--disable-extensions', '--no-sandbox',
                             '--remote-allow-origins=*', f'--remote-debugging-port={port}',
                             f'--user-data-dir={profile}', 'about:blank'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(100):
            try:
                pages = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json', timeout=1))
                page = next(p for p in pages if p['type'] == 'page')
                break
            except Exception as e:
                last_error = repr(e)
                time.sleep(0.1)
        else:
            raise RuntimeError(f'Browser did not start: {last_error}; process exit={proc.poll()}')
        ws = websocket.create_connection(page['webSocketDebuggerUrl'], timeout=20, suppress_origin=True)
        counter = 0

        def call(method, params=None):
            global counter
            counter += 1
            ws.send(json.dumps({'id':counter, 'method':method, 'params':params or {}}))
            while True:
                r = json.loads(ws.recv())
                if r.get('id') == counter:
                    if 'error' in r:
                        raise RuntimeError(r['error'])
                    return r.get('result', {})

        def evaluate(expression):
            r = call('Runtime.evaluate', {'expression':expression, 'returnByValue':True, 'awaitPromise':True})
            if 'exceptionDetails' in r:
                raise RuntimeError(r['exceptionDetails'])
            return r.get('result', {}).get('value')

        call('Emulation.setDeviceMetricsOverride', {'width':1440, 'height':1100, 'deviceScaleFactor':1, 'mobile':False})
        call('Page.navigate', {'url':(HERE/'out/index.html').as_uri()})
        for _ in range(100):
            if evaluate("document.readyState === 'complete' && document.querySelectorAll('.case').length === 4"):
                break
            time.sleep(0.1)
        evaluate("document.querySelectorAll('img').forEach(i=>i.loading='eager')")
        evaluate("Promise.all([...document.images].map(i=>i.decode().catch(()=>{}))).then(()=>true)")
        initial = evaluate("({title:document.title,cases:document.querySelectorAll('.case').length,images:[...document.images].map(i=>({src:i.getAttribute('src'),ok:i.complete&&i.naturalWidth>0})),overflow:document.documentElement.scrollWidth>innerWidth})")
        assert initial['cases'] == 4 and not initial['overflow']
        assert all(i['ok'] for i in initial['images'])
        switches = evaluate("""(async()=>{const results=[];for(const c of document.querySelectorAll('.case')){for(const b of c.querySelectorAll('button')){b.click();const im=c.querySelector('img');await im.decode();results.push({case:c.id,rate:b.dataset.rate,loaded:im.naturalWidth>0,correct:im.getAttribute('src').includes('_bpp_'+b.dataset.rate+'.png'),link:c.querySelector('a.full').getAttribute('href')===im.getAttribute('src'),selected:c.querySelectorAll('button[aria-pressed=true]').length===1});}c.querySelector('button').click();}return results;})()""")
        assert len(switches) == 12 and all(r['loaded'] and r['correct'] and r['link'] and r['selected'] for r in switches)
        evaluate('window.scrollTo(0,0)')
        shot = call('Page.captureScreenshot', {'format':'png'})
        (HERE/'tmp/browser_desktop.png').write_bytes(base64.b64decode(shot['data']))
        call('Emulation.setDeviceMetricsOverride', {'width':390, 'height':844, 'deviceScaleFactor':1, 'mobile':True})
        mobile = evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,overflow:document.documentElement.scrollWidth>innerWidth})')
        assert not mobile['overflow'], mobile
        shot = call('Page.captureScreenshot', {'format':'png'})
        (HERE/'tmp/browser_mobile.png').write_bytes(base64.b64decode(shot['data']))
        result = {'desktop':initial, 'rate_switches':switches, 'mobile':mobile, 'status':'passed'}
        (HERE/'out/data/browser_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'status':'passed','images':len(initial['images']),'switches':len(switches),'mobile_overflow':mobile['overflow']}))
        call('Browser.close')
        ws.close()
    finally:
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
