"""Resumable full risk workflow. Run with global Python, CUDA stage uses local venv."""
import os,sys,subprocess,time,ctypes
from .common import *

def main():
    OUT.mkdir(parents=True,exist_ok=True);status=OUT/'workflow_status.json';kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.SetThreadExecutionState(0x80000001)
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'scripts'),NUMBA_NUM_THREADS='6',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    gpu=ROOT/'.venv-return/Scripts/python.exe';started=time.monotonic()
    stages=[('marginal',sys.executable,'from risk_model.marginal import run_marginals;run_marginals()'),
      ('joint',str(gpu),'from risk_model.joint import run_joint;run_joint()'),
      ('stress',str(gpu),'from risk_model.stress import run_stress;run_stress()'),
      ('probes',str(gpu),'from risk_model.probes import run_probes;run_probes()'),
      ('overlay',sys.executable,'from risk_model.overlay import build_overlay;build_overlay()'),
      ('evaluation',sys.executable,'from risk_model.evaluate import run_evaluation;run_evaluation()'),
      ('plots',str(gpu),'from risk_model.plots import make_plots;make_plots()'),
      ('preservation',sys.executable,'from risk_model.preservation import verify_preservation;verify_preservation()'),
      ('report',sys.executable,'from risk_model.report import build_report;build_report()')]
    try:
        for phase,python,code in stages:
            write_json(status,{'phase':phase,'started':time.strftime('%Y-%m-%d %H:%M:%S'),'config_sha256':sha256(CONFIG)})
            with (OUT/f'{phase}_run.log').open('a',encoding='utf-8') as f:
                subprocess.run([python,'-X','utf8','-c',code],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        failures=read(OUT/'audit.json')['failed']
        if failures:raise RuntimeError(f'Structural audit failed: {failures}')
        write_json(status,{'phase':'complete','seconds':time.monotonic()-started,'audit':failures})
    except BaseException as e:
        write_json(status,{'phase':'failed','error':repr(e),'seconds':time.monotonic()-started});raise
    finally:kernel.SetThreadExecutionState(0x80000000)

if __name__=='__main__':main()
