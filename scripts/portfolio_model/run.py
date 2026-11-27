"""Run portfolio development first, freeze selection, then execute untouched-by-selection tests."""
import ctypes,time,sys,argparse
from .core import *
from .scenarios import Risks
from .backtest import run_backtest,development

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','development','test','benchmark'],default='all');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);kernel=ctypes.WinDLL('kernel32',use_last_error=True);kernel.SetThreadExecutionState(0x80000001)
    try:
        data=Inputs();slope=calibrate_alpha(data)['slope'];risks=Risks(data)
        write_json(OUT/'inputs/return_signal_provenance.json',data.provenance)
        log(f'inputs ready: alpha calibration slope={slope:.6f}')
        if args.stage=='benchmark':
            run_backtest(data,risks,'development','Equal_weight',0,slope,True)
            run_backtest(data,risks,'test','Equal_weight',0,slope,True);return
        if args.stage in ('all','development'):
            write_json(OUT/'workflow_status.json',{'phase':'development','test_results_inspected':False});lock=development(data,risks,slope)
            log(f'Development selected common lambda={lock["common_risk_aversion"]}, model={lock["selected_risk_model"]}')
        else:lock=read(OUT/'locked_selection.json')
        if args.stage in ('all','test'):
            write_json(OUT/'workflow_status.json',{'phase':'test','selection':lock})
            results=[]
            for variant in ['Equal_weight','Alpha_only']+cfg()['risk_models']:
                results.append(run_backtest(data,risks,'test',variant,lock['common_risk_aversion'],slope,True))
            write_json(OUT/'backtests_complete.json',{'complete':True,'results':results,'selection':lock})
            write_json(OUT/'workflow_status.json',{'phase':'backtests_complete','models':len(results),'selection':lock})
    except BaseException as e:
        write_json(OUT/'workflow_status.json',{'phase':'failed','error':repr(e)});raise
    finally:kernel.SetThreadExecutionState(0x80000000)

if __name__=='__main__':main()
