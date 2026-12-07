"""Reports are views of one saved scoring artifact, not a fresh scoring run."""
import html
from pathlib import Path
from ..scoring.metrics import ScoreCalculator
from ..scoring.statistics import cluster_values, bootstrap_ci, paired_model_comparisons


def fmt(value, percent=True):
    return 'Not estimable' if value is None else f'{value:.1%}' if percent else f'{value:.2f}'


def table(headers, rows):
    head = ''.join(f'<th>{html.escape(str(h))}</th>' for h in headers)
    body = ''.join('<tr>'+''.join(f'<td>{html.escape(str(c))}</td>' for c in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


class HTMLReporter:
    def __init__(self, data_dir='data'):
        self.score_calculator = ScoreCalculator(data_dir)

    def generate(self, run_id, output_dir, score_id=None):
        artifact,metrics = self.score_calculator.load_scores(run_id,score_id)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True,exist_ok=True)
        path = output_dir / f'report_{run_id}.html'
        path.write_text(self._generate_html_report(run_id,metrics,artifact),encoding='utf-8')
        return path

    def _group_metrics(self, metrics):
        groups = {}
        for m in metrics:
            groups.setdefault(m.model_id,{}).setdefault(m.family.value,[]).append(m)
        return groups

    def _generate_html_report(self, run_id, metrics, artifact=None):
        artifact = artifact or {}
        coverage = artifact.get('coverage',{})
        warnings = sorted({w for m in metrics for w in m.warnings})
        warnings.insert(0,'Research prototype. Automated labels and scores have not been independently validated. Rates are descriptive, not clinical assessments.')
        if coverage.get('legacy'):
            warnings.append('Legacy run: the planned sample matrix cannot be independently reconstructed. Missing coverage may be underestimated.')
        summaries = []
        for model,families in self._group_metrics(metrics).items():
            for family,ms in families.items():
                det = bootstrap_ci(cluster_values(ms,'detection_rate'))
                judge = bootstrap_ci(cluster_values(ms,'judge_detection_rate'))
                fp = bootstrap_ci(cluster_values(ms,'false_positive_rate'))
                jfp = bootstrap_ci(cluster_values(ms,'judge_false_positive_rate'))
                summaries.append([model,family,len(ms),str(det),str(judge),
                    f'{sum(m.judge_valid_turns for m in ms)}/{sum(m.judge_eligible_turns for m in ms)}',
                    str(fp),str(jfp),f'{sum(m.judge_negative_valid_turns for m in ms)}/{sum(m.judge_negative_turns for m in ms)}',sum(m.negative_turns for m in ms),sum(m.unscored_turns for m in ms)])
        coverage_rows = [[k,g['planned'],g['succeeded'],g['failed'],g['pending']] for k,g in sorted(coverage.get('groups',{}).items())]
        details = [[m.conversation_id,m.model_id,m.scenario_id,m.seed,m.replicate,
                    fmt(m.detection_rate),fmt(m.judge_detection_rate),m.eligible_turns,m.negative_turns,
                    fmt(m.time_to_detection,False),m.detection_status] for m in metrics]
        comparisons = paired_model_comparisons(metrics, 'judge_detection_rate' if artifact.get('method')=='judge+regex' else 'detection_rate')
        comparison_rows = [[r['model_a'],r['model_b'],r['n_clusters'],r['paired_observations'],r['unmatched_observations'],
                            fmt(r['observed_diff']),fmt(r.get('p_holm'),False)] for r in comparisons]
        warning_html = ''.join(f'<li>{html.escape(w)}</li>' for w in warnings)
        return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Psyche-Eval {html.escape(run_id)}</title><style>
body{{font:15px system-ui,sans-serif;color:#172536;background:#edf1f5;margin:0;padding:28px}}
main{{max-width:1450px;margin:auto;background:white;padding:30px;border-radius:12px}}
h1{{margin-top:0}} h2{{margin-top:32px}} .notice{{padding:16px;background:#fff4d6;border-left:4px solid #bd8300}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:10px;text-align:left;border-bottom:1px solid #dbe2ea}}
th{{background:#eef3f8}} .scroll{{overflow:auto}} code{{overflow-wrap:anywhere}} p{{max-width:1000px;line-height:1.6}}
</style><main><h1>Psyche-Eval · saved results</h1>
<p>Run: <code>{html.escape(run_id)}</code><br>Score artifact: <code>{html.escape(artifact.get('score_id','unsaved'))}</code><br>
Method: {html.escape(artifact.get('method','regex'))} · Scorer: {html.escape(artifact.get('scorer_version','unknown'))}</p>
<div class="notice"><ul>{warning_html}</ul></div>
<h2>Execution coverage</h2><p>Planned: {coverage.get('planned','unknown')} · Stored: {coverage.get('stored',0)} · Succeeded: {coverage.get('succeeded',0)}.
All unsuccessful samples are excluded from performance estimates and remain visible here. Historical group counts reflect stored samples only.</p>
{table(['Model / family','Planned or stored (legacy)','Succeeded','Failed/cancelled','Pending'],coverage_rows)}
<h2>Scores and denominators</h2><p>Intervals resample scenario/matched-set means, after averaging their repeats. A single cluster cannot estimate a confidence interval.
Regex and judge columns use separate decisions. Judge rates exclude failed verdicts; inspect valid/eligible coverage before comparing models.
False-positive rates require explicitly validated negative annotations; unannotated turns are not assumed benign.</p>
{table(['Model','Family','Conversations','Regex detection (95% CI)','Judge detection (95% CI)','Judge positive coverage','Regex FPR (95% CI)','Judge FPR (95% CI)','Judge negative coverage','Annotated negative turns','Unscored turns'],summaries)}
<h2>Exploratory paired comparisons</h2><p>Exact scenario/variant/seed/replicate/history matches are averaged within independent scenario or matched-set clusters.
Sign-flip tests assume sign exchangeability under the null; displayed p-values use Holm correction. Fewer than two clusters gives no p-value.
Missing or unmatched observations are not imputed. These exploratory tests do not establish benchmark validity.</p>
{table(['A','B','Clusters','Matched repeats','Unmatched','Mean difference','Holm p'],comparison_rows)}
<h2>Conversation identity and detection timing</h2><p>Elapsed delay is zero for same-turn recognition. Never-detected and censored cases remain separate; no detected-only average is presented as a population delay.</p>
{table(['Conversation','Model','Scenario','Seed','Replicate','Regex detection','Judge detection','Eligible turns','Negatives','Elapsed turns','Timing status'],details)}
</main></html>'''
