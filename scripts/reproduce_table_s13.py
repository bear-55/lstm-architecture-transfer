"""Recompute Supplementary Table S13 from the archived raw NSE scores."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / 'outputs/training_domain_followup_20261102/unseen_aligned/metric_arrays.npz'
ATTRIBUTES = ROOT / 'data/attributes/static_attributes.csv'
OUT = ROOT / 'work/positive_control'

def t3_weights(regions, nboot=20000, seed=20261104):
    groups, gidx = np.unique(regions, return_inverse=True)
    gm = np.eye(len(groups))[gidx]
    counts = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=nboot)
    w = counts / (counts @ gm.sum(0))[:, None]
    return gm, w


def t3_endpoints(Ec, E0, Lc, L0, m, gm, w):
    """Ec/E0/Lc/L0: (seed, basin) early/late scores of candidate and B0 (injection already added
    to the candidate). Returns point estimates and HUC2-bootstrap draws for budget m."""
    sources = np.array(list(combinations(range(10), m)))
    ed = (Ec[sources] - E0[sources]).mean(1)
    choice = ed > 0
    gc = ed.mean(1) > 0
    s0, s1 = L0[sources].mean(1), Lc[sources].mean(1)
    t0 = (L0.sum(0) - m * s0) / (10 - m)
    t1 = (Lc.sum(0) - m * s1) / (10 - m)
    ds, dn = s1 - s0, t1 - t0
    gs, gn = choice * ds, choice * dn
    ggs, ggn = gc[:, None] * ds, gc[:, None] * dn
    point = dict(G_same=gs.mean(), G_new=gn.mean(), G_global_new=ggn.mean(), D=(gs - gn).mean(),
                 inc_new=(gn - ggn).mean())
    lv = np.stack([gs.mean(0), gn.mean(0)]) @ gm
    aed, ads, adn = ed @ gm, ds @ gm, dn @ gm
    out = {k: np.empty(len(w)) for k in point}
    for st in range(0, len(w), 1000):
        ww = w[st:st + 1000]
        bgs, bgn = (ww @ lv.T).T
        bgc = ww @ aed.T > 0
        bggn = np.mean(bgc * (ww @ adn.T), axis=1)
        out['G_same'][st:st + 1000] = bgs
        out['G_new'][st:st + 1000] = bgn
        out['G_global_new'][st:st + 1000] = bggn
        out['D'][st:st + 1000] = bgs - bgn
        out['inc_new'][st:st + 1000] = bgn - bggn
    return point, out



def main():
    with np.load(SCORES, allow_pickle=False) as archive:
        metric = archive['metrics'].tolist().index('nse')
        early = archive['earlier'][..., metric]
        late = archive['later'][..., metric]
        basins = archive['basins']
        models = archive['models'].tolist()
        groups, weights = t3_weights(archive['regions'])

    attributes = pd.read_csv(ATTRIBUTES, dtype={'gauge_id': str}).set_index('gauge_id').loc[basins]
    baseline = models.index('B0')
    rows, diagnostics = [], []
    for attribute, label in [('frac_snow', 'Snow fraction'), ('aridity', 'Aridity')]:
        values = attributes[attribute].to_numpy()
        assert np.isfinite(values).all()
        signs = np.where(values > np.median(values), 1, -1)
        for model in ['M1', 'EA']:
            candidate = models.index(model)
            row = {'Grouping attribute': label, 'Contrast': model + '/B0'}
            for amplitude in (0.0, 0.020, 0.075):
                offset = amplitude * signs
                point, draws = t3_endpoints(early[candidate] + offset, early[baseline],
                                            late[candidate] + offset, late[baseline],
                                            5, groups, weights)
                increment = point['inc_new']
                lower, upper = np.quantile(draws['inc_new'], [0.025, 0.975])
                oracle = np.maximum(offset, 0).mean() - max(offset.mean(), 0)
                if amplitude == 0:
                    unperturbed = increment
                else:
                    interval = f'{increment:.4f} [{lower:.4f}, {upper:.4f}]'
                    row[f'±{amplitude:.3f} NSE'] = interval.replace('-', '−')
                diagnostics.append({
                    'attribute': attribute, 'model': model, 'amplitude': amplitude,
                    'positive_offset_group_size': int((signs > 0).sum()), 'catchments': len(basins),
                    'increment': increment, 'low95': lower, 'high95': upper, 'oracle_increment': oracle,
                    'recovery': (increment - unperturbed) / oracle if oracle else np.nan,
                })
            rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'Table_S13.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / 'diagnostics.csv', index=False)
    print(f'Wrote Table S13 and diagnostics to {OUT}')


if __name__ == '__main__':
    main()
