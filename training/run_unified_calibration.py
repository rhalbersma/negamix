# SPDX-License-Identifier: BSL-1.0
"""Fresh NNUE and exact-tabular-teacher reference adapter for unified calibration."""
import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from calibration_neural import resume_metadata
from closed_loop_cfr import ClosedLoop
from four_quadrant_cfr import initial
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, snapshot_targets
from unified_calibration import CONTEXTS, Config, calibrate, classify_merit, proposal_scale


class Adapter:
    def __init__(self,game,seed,width,config):
        self.config=config
        cfg=Experiment(game,seed,'sparse',config.adam_steps,batch=config.rounds_per_fit,
                       adam='persistent')
        self.run,self.setup=make_run(game,seed,width,'negamix','equal',cfg)
        self.run.state=initial(self.run.game.game.counts,self.run.game.width)
        self.run.snapshot=self.run.last_deployed=None
        self.local_rounds=0

    def enter(self,phase):
        run=self.run
        run.setup=run.fitter.setup=replace(self.setup,phase=phase,freeze_teacher=phase=='A',target='average')
        run.snapshot=run.last_deployed=None
        self.local_rounds=0
        if phase=='A':
            run.backend.advance(run.state,0,self.config.teacher_bootstrap_rounds)
            run.rounds=self.config.teacher_bootstrap_rounds
            run.training_passes+=run.rounds*run.backend.passes_per_round

    def save(self,path):
        r=self.run
        row=dict(rounds=r.rounds,seconds=0.,adam_steps=r.fitter.adam_steps,
                 proposal_adam_steps=r.adam_steps,training_passes=r.training_passes,
                 training_seconds=r.training_seconds,fit_seconds=r.fitter.seconds,
                 local_rounds=self.local_rounds,phase=r.setup.phase,
                 torch_rng=torch.get_rng_state().tolist())
        r.save(path,row)

    def restore(self,path):
        r=self.run
        r.optimizers.clear()
        saved=r.restore(path,fork=True)
        row=saved['progress']
        r.setup=r.fitter.setup=type(self.setup)(**saved['setup'])
        self.local_rounds=row['local_rounds']
        # A first-fit checkpoint can precede Adam initialisation. Restore that
        # absence explicitly because the legacy restore only loads present slots.
        if saved['playing_optimizers'] is None:
            r.fitter.full=r.fitter.sparse=None
        r.last_deployed=r.snapshot=None
        resume_metadata(r,row)
        torch.set_rng_state(torch.tensor(row['torch_rng'],dtype=torch.uint8))

    def fit(self):
        r,c=self.run,self.config
        phase=r.setup.phase
        proposal=(r.read(r.current_net) if phase in ('C','D') else
                  r.playing_proposal() if phase=='E' else None)
        first=0. if proposal is None else proposal_scale(r.state[0],proposal,c.trust_tv)
        elapsed=perf_counter()
        passes=r.training_passes
        opened_round=r.rounds
        with TemporaryDirectory() as scratch:
            file=Path(scratch)/'incumbent.pt.gz'
            self.save(file)
            for attempt in range(c.max_backtracks+1):
                if attempt:
                    self.restore(file)
                step_scale=c.backoff**attempt
                alpha=first*step_scale
                if phase!='A':
                    if proposal is not None:
                        r.state[0][:]=(1-alpha)*r.state[0]+alpha*proposal
                    r.backend.advance(r.state,r.rounds,r.rounds+c.rounds_per_fit)
                    r.rounds+=c.rounds_per_fit
                    r.training_passes+=c.rounds_per_fit*r.backend.passes_per_round
                if phase in ('C','D'):
                    ClosedLoop.fit(r,r.current_net,r.state[0],'current')
                r.snapshot=snapshot_targets(r.game,r.snapshot_policy(),r.setup.tremble,r.setup)
                target=r.snapshot.tensors(r.game)
                with torch.no_grad():
                    before=float(r.fitter.losses(target)[0])
                self.local_rounds+=c.rounds_per_fit
                # Fitter internally uses lr = 1e-3 / sqrt(1 + clock/16).
                fit_clock=16*((1+self.local_rounds/16)/step_scale**2-1)
                r.last_update=r.fitter.fit(target,fit_clock,c.adam_steps)
                with torch.no_grad():
                    after=float(r.fitter.losses(target)[0])
                verdict=classify_merit(before,after)
                if verdict!='nonfinite' and (not c.require_monotone_merit or verdict!='increased'):
                    r.fits_done+=1
                    return dict(accepted=True,adam=r.fitter.adam_steps,teacher_rounds=r.rounds,
                                phase_rounds=self.local_rounds,proposal_alpha=alpha,attempts=attempt+1,
                                attempted_adam=c.adam_steps*(attempt+1),merit_before=before,merit_after=after,merit_class=verdict,
                                attempted_teacher_rounds=(r.rounds-opened_round)*(attempt+1),
                                committed_passes=r.training_passes-passes,seconds=perf_counter()-elapsed)
            self.restore(file)
        return dict(accepted=False,adam=r.fitter.adam_steps,teacher_rounds=r.rounds,
                    attempts=c.max_backtracks+1,attempted_adam=c.adam_steps*(c.max_backtracks+1),
                    attempted_teacher_rounds=(0 if phase=='A' else c.rounds_per_fit)*(c.max_backtracks+1),
                    seconds=perf_counter()-elapsed)


def observe(adapter):
    result=adapter.run.metrics()
    return {k:result[k] for k in CONTEXTS}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game')
    parser.add_argument('output',type=Path)
    parser.add_argument('--width',type=int,nargs=2,required=True,help='existing certified capacity metadata')
    parser.add_argument('--through',choices=tuple('ABCDE'),default='E')
    parser.add_argument('--max-fits',type=int,default=Config.max_fits)
    parser.add_argument('--monotone-merit',action='store_true')
    parser.add_argument('--no-exact-observer',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=calibrate(lambda seed,c:Adapter(args.game,seed,tuple(args.width),c), args.output,
                     {'game':args.game,'width':args.width,'adapter_version':1}, .001,None if args.no_exact_observer else observe,
                     Config(max_fits=args.max_fits,require_monotone_merit=args.monotone_merit),args.through)
    for k,v in result['phases'].items():
        print(k,v['progress'],result['certification'][k]['status'],flush=True)


if __name__=='__main__':
    main()
