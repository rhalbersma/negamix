"""Plot the reduced Jacobian spectrum and its observed rates. BSL-1.0."""
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['svg.hashsalt'] = 'negamix-perturbed-spectrum'
import matplotlib.pyplot as plt
import numpy as np

from perturbed_rps_spectrum import tuned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    with gzip.open(a.data/'radius-map.csv.gz', 'rt') as stream:
        rows = np.loadtxt(stream, delimiter=',', skiprows=1)
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for axis, eta in zip(axes.flat, (.1,10,1000)):
        sub = rows[rows[:,0] == eta]
        alpha, gamma = np.unique(sub[:,1]), np.unique(sub[:,2])
        panel = axis.pcolormesh(gamma, alpha, sub[:,3].reshape(len(alpha),len(gamma)),
                                vmin=.7,vmax=1.05,shading='nearest')
        axis.set(title=f'Spectral radius at η={eta:g}',xlabel='Magnet movement γ',
                 ylabel='Magnet strength α',yscale='log')
        if eta == .1:
            axis.scatter([.05],[1],marker='x',color='white',label='Published')
        else:
            _,strength,movement=tuned(eta)
            axis.scatter([movement],[strength],marker='x',color='white',label='Critical damping')
        axis.legend(fontsize=8)
        fig.colorbar(panel,ax=axis)
    axis=axes[1,1]
    with gzip.open(a.data/'trajectories.csv.gz','rt') as stream:
        trajectories=list(csv.DictReader(stream))
    for trial in ('published','eta10','eta100','eta1000'):
        values=[(int(r['update']),float(r['exploitability'])) for r in trajectories
                if r['parameters']==trial and r['initialization']=='42' and int(r['update'])>0]
        if values:
            axis.loglog(*zip(*values),label=trial)
    axis.axhline(1e-6,color='0.4',linestyle=':',label='Gate')
    axis.set(title='Perturbed RPS from seed 42',xlabel='Strategic update',ylabel='Exact exploitability')
    axis.legend(fontsize=8)
    fig.savefig(a.output,metadata={'Date':None})
    if a.output.suffix=='.svg':
        a.output.write_text('\n'.join(x.rstrip() for x in a.output.read_text().splitlines())+'\n')


if __name__=='__main__':
    main()
