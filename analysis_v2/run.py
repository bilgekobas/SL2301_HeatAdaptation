"""Launch from a clone or an exported project. All paths resolved from this file."""
from pathlib import Path
import argparse, os, shutil, subprocess, sys, tempfile
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
def run(path, cwd=ROOT, args=()):
    print('Running', path, flush=True)
    subprocess.run([sys.executable, str(ROOT/path), *args], cwd=cwd, check=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, help='Original 01 Data directory')
    parser.add_argument('--epochs',type=Path,help='Reuse a validated v2 epoch CSV instead of reprocessing Shimmer exports')
    parser.add_argument('--render',action='store_true',help='Render private Quarto sources if available')
    parser.add_argument('--public',action='store_true',help='Recalculate aggregate contrasts and the ECG figure from a fork')
    a=parser.parse_args()
    if a.public:
        if a.study or a.epochs or a.render:
            parser.error('--public cannot be combined with private data or rendering')
        for script in ('public_models','validate','check_cbt','contrasts'):
            run(f'scripts/{script}.py')
        return
    data=ROOT/'data'
    data.mkdir(exist_ok=True)
    if not a.study and not (data/'sessions.csv').exists():
        parser.error('Supply --study with authorized files or use --public for the aggregate reconstruction')
    if a.study:
        os.environ['PHYSIO_ROOT']=str(a.study.resolve()/'02 Physio')
        if not a.epochs:
            with tempfile.TemporaryDirectory(prefix='acfr_') as work:
                for step in ('extract','ecg','merge_windows','screen'):
                    run(f'scripts/ecg/{step}.py',work)
                shutil.copyfile(Path(work)/'hrv_processed.csv',data/'hrv_processed.csv')
        run('scripts/prepare_inputs.py',args=[str(a.study.resolve())])
        run('scripts/prepare_cbt.py')
    if a.epochs and a.epochs.resolve()!=data/'hrv_processed.csv':
        shutil.copyfile(a.epochs,data/'hrv_processed.csv')
    for name in ('derived_bp','sensitivity','windows','contrasts','regional','cbt','check_cbt'):
        run(f'scripts/{name}.py')
    run('optional_bayesian/analysis.py')
    run('scripts/public_models.py',args=['--export'])
    run('scripts/validate.py')
    if a.render:
        run('scripts/render_without_kernel.py')
if __name__=='__main__':
    main()
