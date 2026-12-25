"""Portable entry point for the validated fast preparation and training code."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
FAST = ROOT / 'open4dgs-fast'
def invoke(*cmd, **extra_env):
    env = os.environ.copy()
    env.update({k:str(v) for k,v in extra_env.items()})
    env.setdefault('OPEN4DGS_TRIGS', str(ROOT / 'open4dgs-trigs'))
    subprocess.run([sys.executable, '-u', *map(str,cmd)], env=env, check=True)
def plan(a):
    base=a.output.resolve()
    pts=base/'keyframes.npz'
    small=base/'keyframes_train.npz'
    prep=[FAST/'prep_run.py','--timing',base/'prep_timing.json',
          '--reference-json',a.reference,'--images-root',a.images,'--masks-root',a.masks,
          '--frame-start',a.start,'--frame-end',a.end,'--frame-step',a.anchor_step,
          '--fps',a.fps,'--camera-neighbors',a.neighbors,'--wide-baseline-per-camera',0,
          '--subkeyframe-min-speed',0,'--roma-num-matches',a.matches,'--output-path',pts]
    train=[FAST/'train_run.py','--data-dir',a.data,'--output-dir',base/'run','--npz-path',small,
           '--config.n-steps',a.steps,'--config.batch-cameras',a.batch_cameras,
           '--config.frame-sampling-fast-visits',0,'--config.viewer-snapshot-every',1000,
           '--config.viewer-snapshot-keep-last',1]
    if a.holdout:
        train+=['--config.holdout-views',*a.holdout]
    return base,pts,small,prep,train
def main():
    if len(sys.argv)>1 and sys.argv[1]=='prep':
        invoke(FAST/'prep_run.py',*sys.argv[2:])
        return
    if len(sys.argv)>1 and sys.argv[1]=='train':
        invoke(FAST/'train_run.py',*sys.argv[2:],FAST_DATA=1,FAST_SSIM=1,SSIM_GROUPED=0)
        return
    if len(sys.argv)>1 and sys.argv[1]=='export':
        invoke('-m','trigs.cli.export_plys',*sys.argv[2:])
        return
    parser=argparse.ArgumentParser(epilog='Commands: run, check-gpu, prep, train, export.')
    s=parser.add_subparsers(dest='command',required=True)
    s.add_parser('check-gpu',help='Verify torch, CUDA, prep backends and native extensions')
    p=s.add_parser('run',help='Fast prep + training from a calibrated image sequence')
    for name in ('reference','images','masks','data','output'):
        p.add_argument('--'+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--end',type=int,required=True)
    p.add_argument('--camera-count',type=int,required=True,help='Preparation camera count for cache sizing; cameras are read from inputs')
    p.add_argument('--holdout',type=int,nargs='+',default=[])
    for opt,v in [('anchor-step',2),('steps',10000),('batch-cameras',4),('neighbors',6),
                  ('matches',3000),('points-per-anchor',25862)]:
        p.add_argument('--'+opt,type=int,default=v)
    p.add_argument('--fps',type=float,default=25)
    p.add_argument('--dry-run',action='store_true')
    a=parser.parse_args()
    if a.command=='check-gpu':
        invoke(ROOT/'check_gpu.py')
        return
    if a.start>a.end or not all(v>0 for v in (a.camera_count,a.anchor_step,a.steps,a.batch_cameras,a.neighbors,a.matches,a.fps,a.points_per_anchor)):
        parser.error('Bad frame range or nonpositive parameter')
    base,pts,small,prep,train=plan(a)
    if a.dry_run:
        print('PREPARATION:', *prep)
        print('POINT BUDGET PER ANCHOR:',a.points_per_anchor)
        print('TRAINING:', *train)
        return
    for x in (a.reference,a.images,a.masks,a.data):
        if not x.exists():
            parser.error(f'Input not found: {x}')
    if not a.reference.is_file() or not all(x.is_dir() for x in (a.images,a.masks,a.data)):
        parser.error('Reference must be a file; images, masks and data must be directories')
    base.mkdir(parents=True,exist_ok=True)
    if any(base.iterdir()):
        parser.error(f'Use an empty output folder: {base}')
    print('PREPARATION',flush=True)
    invoke(*prep,PREP_CAMERAS=a.camera_count)
    import numpy as np
    with np.load(pts) as z:
        rows=len(z['times'])
        keep=a.points_per_anchor*int(z['n_keyframes'])
    if rows>keep:
        invoke(ROOT/'open4dgs-core/prep/init/downsize-npz.py',pts,small,'--target-count',keep)
    else:
        import shutil
        shutil.copyfile(pts,small)
    print('TRAINING',flush=True)
    invoke(*train,FAST_DATA=1,FAST_SSIM=1,SSIM_GROUPED=0,TRAIN_REPORT=base/'train_timing.json')
    model=base/'run'/'trigs_ckpt.pt'
    if not model.is_file():
        raise SystemExit(f'Trainer did not write {model}')
    print(model,flush=True)
if __name__=='__main__':
    main()

