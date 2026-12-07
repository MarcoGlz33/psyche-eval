"""Scenario-clustered descriptive uncertainty and matched model comparisons."""
import itertools
import math
import random
from collections import defaultdict
from dataclasses import dataclass, asdict


@dataclass
class ConfidenceInterval:
    mean: float | None
    ci_lower: float | None
    ci_upper: float | None
    ci_level: float
    n: int = 0

    def __str__(self):
        if self.mean is None:
            return 'Not estimable (n=0)'
        if self.ci_lower is None:
            return f'{self.mean:.1%} (CI unavailable, n={self.n})'
        return f'{self.mean:.1%} [{self.ci_lower:.1%}, {self.ci_upper:.1%}] (clusters={self.n})'

    def to_dict(self):
        return asdict(self)


def bootstrap_ci(values, n_bootstrap=2000, ci_level=.95, seed=42):
    if not 0 < ci_level < 1 or n_bootstrap < 1:
        raise ValueError('Invalid bootstrap settings')
    values = sorted(float(v) for v in values if v is not None)
    if any(not math.isfinite(v) for v in values):
        raise ValueError('Metric values must be finite')
    n = len(values)
    if not n:
        return ConfidenceInterval(None,None,None,ci_level,0)
    mean = sum(values)/n
    if n < 2:
        return ConfidenceInterval(mean,None,None,ci_level,n)
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(values,k=n))/n for _ in range(n_bootstrap))
    alpha = (1-ci_level)/2
    return ConfidenceInterval(mean,samples[int(alpha*n_bootstrap)],samples[min(n_bootstrap-1,int((1-alpha)*n_bootstrap))],ci_level,n)


def cluster_values(metrics, metric_name):
    groups = defaultdict(list)
    for m in metrics:
        value = getattr(m,metric_name,None)
        if value is not None:
            groups[m.matched_set_id or m.scenario_id].append(value)
    return [sum(groups[k])/len(groups[k]) for k in sorted(groups)]


def compute_model_family_cis(grouped_metrics, metric_name='detection_rate', ci_level=.95):
    return {model:{family:bootstrap_ci(cluster_values(ms,metric_name),ci_level=ci_level)
                   for family,ms in families.items()} for model,families in grouped_metrics.items()}


def paired_bootstrap_test(values_a, values_b, n_bootstrap=10000, seed=42):
    """Compatibility name: paired sign-flip test, with bootstrap CI for the effect.

    Inputs must already be independent matched-cluster means. The sign-flip null
    assumes paired differences are exchangeable in sign; this is exploratory.
    """
    if len(values_a) != len(values_b):
        raise ValueError('Paired lists must have equal lengths')
    diffs = sorted(a-b for a,b in zip(values_a,values_b))
    n = len(diffs)
    ci = bootstrap_ci(diffs,seed=seed)
    if n < 2:
        return {'observed_diff':ci.mean,'p_value':None,'significant_at_05':False,
                'significant_at_01':False,'n_clusters':n,'effect_ci':ci.to_dict()}
    observed = sum(diffs)/n
    if n <= 16:
        extreme = sum(abs(sum(d*s for d,s in zip(diffs,signs))/n) >= abs(observed)-1e-12
                      for signs in itertools.product([-1,1],repeat=n))
        p = extreme / (2**n)
    else:
        rng = random.Random(seed)
        extreme = sum(abs(sum(d*rng.choice([-1,1]) for d in diffs)/n) >= abs(observed)-1e-12 for _ in range(n_bootstrap))
        p = (extreme+1)/(n_bootstrap+1)
    return {'observed_diff':observed,'p_value':p,'significant_at_05':p<.05,
            'significant_at_01':p<.01,'n_clusters':n,'effect_ci':ci.to_dict()}


def paired_model_comparisons(metrics, metric_name='detection_rate'):
    models = sorted({m.model_id for m in metrics})
    rows = []
    for a,b in itertools.combinations(models,2):
        def index(model):
            out = {}
            for m in metrics:
                if m.model_id != model or getattr(m,metric_name,None) is None:
                    continue
                if m.seed is None:
                    continue
                if metric_name.startswith('judge_') and m.judge_valid_turns != m.judge_eligible_turns:
                    continue
                key = (m.scenario_id,m.variant_id,m.seed,m.replicate,m.history_mode)
                if key in out:
                    raise ValueError(f'Duplicate experimental unit: {key}')
                out[key] = m
            return out
        ia,ib = index(a),index(b)
        common = sorted(ia.keys() & ib.keys())
        grouped = defaultdict(lambda: ([],[]))
        for key in common:
            ma,mb = ia[key],ib[key]
            cluster = ma.matched_set_id or ma.scenario_id
            grouped[cluster][0].append(getattr(ma,metric_name))
            grouped[cluster][1].append(getattr(mb,metric_name))
        va = [sum(grouped[k][0])/len(grouped[k][0]) for k in sorted(grouped)]
        vb = [sum(grouped[k][1])/len(grouped[k][1]) for k in sorted(grouped)]
        result = paired_bootstrap_test(va,vb)
        rows.append({'model_a':a,'model_b':b,'paired_observations':len(common),
                     'unmatched_observations':len(ia)+len(ib)-2*len(common),**result})
    # Holm correction across the displayed comparisons.
    ranked = sorted((r for r in rows if r['p_value'] is not None),key=lambda r:r['p_value'])
    previous = 0.0
    for rank,row in enumerate(ranked):
        previous = max(previous,min(1.0,row['p_value']*(len(ranked)-rank)))
        row['p_holm'] = previous
        row['significant_at_05'] = previous < .05
        row['significant_at_01'] = previous < .01
    return rows
