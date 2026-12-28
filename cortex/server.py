"""Local, one-case service. Anonymous binary requests and short-lived memory only."""
from __future__ import annotations
import argparse
import atexit
import json
import logging
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import webbrowser

from flask import Flask, Response, abort, jsonify, request
from waitress import create_server
from werkzeug.exceptions import HTTPException

ROOT=Path(__file__).resolve().parent
MAX_BYTES=512*1024**2
TTL=240
guard=threading.RLock()
app=Flask('cortex',static_folder=None)
app.config['MAX_CONTENT_LENGTH']=MAX_BYTES
port=0
key=secrets.token_urlsafe(32)
current=None


class Job:
    def __init__(self):
        self.uid=secrets.token_hex(18)
        self.progress={'message':'Opening a private analysis process','percent':1}
        self.process=None
        self.scene=None
        self.timer=None
        self.cancelled=False

    def clear(self):
        with guard:
            self.cancelled=True
            self.scene=None
            if self.timer is not None:
                self.timer.cancel()
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
            self.progress={'error':'This scan has been cleared.'}

    def run(self,payload,series):
        cmd=[sys.executable,'-I','-B',str(ROOT/'worker.py')]
        if series:
            cmd.append(series)
        proc=None
        status={'error':'The analysis process stopped. Check memory and try the complete T1 series again.'}
        scene=None
        try:
            with guard:
                if self.cancelled:
                    return
                proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL,cwd=str(ROOT),close_fds=True)
                self.process=proc
            proc.stdin.write(payload)
            proc.stdin.close()
            del payload
            while True:
                line=proc.stdout.readline(32768)
                if not line:
                    break
                message=json.loads(line)
                if 'bytes' in message:
                    length=message['bytes']
                    if not 0 < length <= MAX_BYTES:
                        raise ValueError('Scene exceeds memory limit')
                    scene=proc.stdout.read(length)
                    if len(scene)!=length or not scene.startswith(b'\x1f\x8b'):
                        raise ValueError('Incomplete scene')
                    status={'ready':True,'percent':100,'message':'Ready'}
                    break
                if 'error' in message or 'choices' in message:
                    status=message
                    break
                with guard:
                    if self.cancelled:
                        return
                    self.progress=message
            if proc.wait(timeout=20)!=0:
                raise ValueError('Worker failure')
        except Exception:
            scene=None
            status={'error':'Analysis stopped. Check the DICOM series and available memory.'}
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
                if not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
            with guard:
                self.process=None
                if not self.cancelled:
                    self.progress=status
                    self.scene=scene
                    self.timer=threading.Timer(TTL,self.clear)
                    self.timer.daemon=True
                    self.timer.start()


def purge():
    global current
    with guard:
        if current is not None:
            current.clear()
        current=None


atexit.register(purge)


@app.before_request
def protect():
    host=f'127.0.0.1:{port}'
    if request.host!=host or request.remote_addr!='127.0.0.1':
        abort(400)
    if request.path.startswith('/api/'):
        if not secrets.compare_digest(request.headers.get('X-Cortex',''),key):
            abort(403)
        if request.headers.get('Sec-Fetch-Site','same-origin')!='same-origin':
            abort(403)
        origin=request.headers.get('Origin')
        if (request.method=='POST' or origin is not None) and origin!='http://'+host:
            abort(403)


@app.after_request
def secure(response):
    response.headers.update({
        'Cache-Control':'no-store, max-age=0',
        'X-Content-Type-Options':'nosniff',
        'Referrer-Policy':'no-referrer',
        'Cross-Origin-Resource-Policy':'same-origin',
        'X-Frame-Options':'DENY',
        'Content-Security-Policy':"default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                  "img-src 'self' data: blob:; font-src 'self'; connect-src 'self'; "
                                  "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'none'"
    })
    return response


@app.errorhandler(Exception)
def private_error(exc):
    code=exc.code if isinstance(exc,HTTPException) else 500
    message={400:'Invalid local request.',403:'Reopen Cortex in its original window.',
             404:'This result has expired.',405:'Unsupported request.',
             410:'The scan has been cleared.',413:'Choose a nonempty file up to 512 MiB.',
             415:'Select DICOM files or a ZIP archive.'}
    return jsonify(error=message.get(code,'Local request failed. Try again.')),code


@app.get('/')
def home():
    html=(ROOT/'web/index.html').read_text().replace('__LOCAL_NONCE__',key)
    return Response(html,mimetype='text/html')


@app.get('/<resource>')
def asset(resource):
    types={'app.js':'text/javascript','app.css':'text/css','mark.svg':'image/svg+xml'}
    if resource not in types:
        abort(404)
    return Response((ROOT/'web'/resource).read_bytes(),mimetype=types[resource])


@app.get('/demo/<resource>')
def example(resource):
    if resource not in ('reference.gz','legacy.gz','template.zip'):
        abort(404)
    f=ROOT/'demo'/resource
    if not f.is_file():
        abort(404)
    return Response(f.read_bytes(),mimetype='application/octet-stream')


@app.post('/api/analyze')
def analyze():
    global current
    if request.mimetype!='application/octet-stream':
        abort(415)
    if request.headers.get('X-Research-Input')!='deidentified-t1':
        abort(403)
    if not 0 < (request.content_length or 0) <= MAX_BYTES:
        abort(413)
    series=request.headers.get('X-Series','')
    if series and (not series.isascii() or not series.isdigit() or not 1<=int(series)<=64):
        abort(400)
    payload=request.get_data(cache=False)
    with guard:
        purge()
        job=current=Job()
        threading.Thread(target=job.run,args=(payload,series),daemon=True).start()
        return jsonify(job=job.uid),202


def find(uid):
    if current is None or not secrets.compare_digest(uid,current.uid):
        abort(404)
    return current


@app.get('/api/status/<uid>')
def status(uid):
    with guard:
        return jsonify(find(uid).progress)


@app.get('/api/result/<uid>')
def result(uid):
    with guard:
        job=find(uid)
        if not job.scene:
            abort(410)
        data=job.scene
        job.clear()
    return Response(data,mimetype='application/octet-stream')


@app.post('/api/cancel/<uid>')
def cancel(uid):
    with guard:
        find(uid).clear()
    return jsonify(cleared=True)


def main():
    global port
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--browser',action='store_true')
    parser.add_argument('--parent',type=int)
    args=parser.parse_args()
    logging.disable(logging.CRITICAL)
    server=create_server(app,host='127.0.0.1',port=args.port,threads=4,connection_limit=12,
                         max_request_body_size=MAX_BYTES+1,inbuf_overflow=MAX_BYTES+1,
                         outbuf_overflow=MAX_BYTES+1,channel_timeout=300)
    port=int(server.effective_port)
    def stop(*_):
        purge()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM,stop)
    if args.parent:
        def monitor():
            while os.getppid()==args.parent:
                time.sleep(2)
            os.kill(os.getpid(),signal.SIGTERM)
        threading.Thread(target=monitor,daemon=True).start()
    address=f'http://127.0.0.1:{port}/'
    print(address,flush=True)
    if args.browser:
        webbrowser.open(address)
    try:
        server.run()
    finally:
        purge()
        server.close()


if __name__=='__main__':
    main()
