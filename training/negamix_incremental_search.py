"""Bind a disposable response-map cache to the existing search. BSL-1.0."""

from time import perf_counter

from negamix_block_cache import ResponseBooks
from negamix_direction_search import DirectionSearch


class IncrementalSearch(DirectionSearch):
    def __init__(self,*args,incremental=True,cache_capacity=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.books=ResponseBooks(self.public,cache_capacity) if incremental else None

    def model(self,forest,depth,hero):
        if self.books is None:
            return super().model(forest,depth,hero)
        started=perf_counter()
        model,hit,changed=self.books.acquire(forest,self.layout(forest,depth),depth,
                                             self.incumbent,hero)
        if not hit:
            self.approx.pop((forest.observation,depth,hero),None)
        return model,hit,changed,perf_counter()-started

    def discard_computation(self):
        """The incumbent, error ledger and optimizer history survive."""
        if self.books is not None:
            self.books.cached.clear()
        self.maps.clear()
        self.leaves.clear()
        self.approx.clear()
        self.layouts.clear()

    @property
    def working_bytes(self):
        return super().working_bytes+(self.books.nbytes if self.books is not None else 0)
