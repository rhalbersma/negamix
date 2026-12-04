# SPDX-License-Identifier: BSL-1.0
"""Change only the frozen teacher source for a matched Kuhn-3 Phase A comparison."""
import gzip,sys,hashlib
from pathlib import Path
import torch
from run_unified_calibration import Adapter,observe
from unified_calibration import Config,calibrate

root,teacher=map(Path,sys.argv[1:3])
torch.set_num_threads(1)
class ReferenceTeacher(Adapter):
    def enter(self,phase):
        # Initialise the same phase, with no synthetic bootstrap traversals.
        super().enter(phase)
        with gzip.open(teacher,'rb') as stream:
            data=torch.load(stream,weights_only=False)
        self.run.state=data['state']
        self.run.rounds=data['progress'].get('rounds',data['progress'].get('iteration',0))
        self.run.training_passes=self.run.rounds*self.run.backend.passes_per_round

for label,cls in [('fresh',Adapter),('archived',ReferenceTeacher)]:
    result=calibrate(lambda seed,c:cls('kuhn',seed,(128,32),c), root/label,
        {'fixture':label,'teacher_sha256':hashlib.sha256(teacher.read_bytes()).hexdigest()},
        .001,observe,Config(max_fits=40,teacher_bootstrap_rounds=4096 if label=='fresh' else 0),'A')
    print(label,result['certification']['A']['status'],
          [max(v['scores'][-1].values())*1000 for v in result['certification']['A']['seeds'].values()],flush=True)
