"""Use coordinated proposals behind the composition certificate. BSL-1.0."""

from dataclasses import asdict
from time import perf_counter

from negamix_directions import blocked_ray,coordinated
from negamix_nested import NestedSearch


class DirectionSearch(NestedSearch):
    def __init__(self,*args,directions=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.directions=directions

    def refine_candidate(self,model,boundary,candidate):
        if not self.directions or self.perfect or not len(model.hero_infos):
            return candidate,{}
        start=perf_counter()
        blocked=blocked_ray(self.public,model,self.incumbent,candidate,boundary)
        meta=dict(direction_blocked=blocked,direction_gate_seconds=perf_counter()-start)
        if not blocked:
            return candidate,meta
        result,_,w=coordinated(self.public,model,self.incumbent,candidate,boundary)
        return result,dict(**meta,**{f'direction_{k}':v for k,v in asdict(w).items()})
