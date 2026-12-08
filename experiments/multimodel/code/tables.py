"""Generate the primary manuscript table and supplementary comparisons."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
T=json.loads((R/'evidence/paper_tables.json').read_bytes())
S=json.loads((R/'evidence/statistics.json').read_bytes())
def interval(x,b):
    return f"{100*x:.1f} [{100*b[0]:.1f}, {100*b[1]:.1f}]"
def main():
    rows=[]
    for m in ('8B','14B'):
        for d in ('mmlu','bbh'):
            r=next(x for x in T['frozen'] if (x['model'],x['dataset'],x['other'])==(m,d,'dense'))
            assert r['n']==r['metered']
            rows.append(" & ".join([m,d.upper(),str(r['n']),f"{r['correct'][0]} / {r['correct'][1]}",interval(r['difference'],r['accuracy_ci']),interval(r['saving'],r['saving_ci'])])+r" \\")
    tex=r"""\begin{table}[htbp]\centering\small
\caption{Prespecified matched held-out questions. AR and D denote AgentRoute and dense. Brackets give pointwise 95\% intervals. The accuracy difference is AR minus D; positive token saving favors AR.}
\begin{tabular}{llrrll}\toprule
Model & Set & Pairs & Correct AR / D & Accuracy $\Delta$, pp & Tokens saved, \% \\ \midrule
"""+'\n'.join(rows)+r"""
\bottomrule\end{tabular}\label{tab:heldout}\end{table}
"""
    (R/'heldout_table.tex').write_text(tex,encoding='utf8')
    sec=['# Supplementary comparisons','All differences are AgentRoute minus the comparison arm unless indicated. Positive token savings favor AgentRoute. Only jointly scored, observed comparisons are listed. Only paired, jointly metered questions enter token estimates. Baseline libraries are adapted to the common harness.']
    for k,title in [('frozen','Frozen comparison'),('available','Overlapping available-question sensitivity')]:
        sec+=[f'## {title}','|Model|Dataset|Comparator|Correct AR / other|Scored / metered pairs|Accuracy difference, pp [95% interval]|Adjusted p|Online tokens saved, % [95% interval]|',
              '|---|---|---|---|---|---|---|---|']
        for r in T[k]:
            sec.append('| '+' | '.join(map(str,[r['model'],r['dataset'].upper(),r['other'],f"{r['correct'][0]} / {r['correct'][1]}",f"{r['n']} / {r['metered']}",interval(r['difference'],r['accuracy_ci']),f"{r['holm']:.4f}",interval(r['saving'],r['saving_ci'])]))+' |')
    sec+=['## Fixed-round private-clue comparisons','|Model|Comparator|Correct AR / other, each out of 144|Accuracy difference, pp [clustered 95% interval]|Holm p|AR / other mean tokens|','|---|---|---|---|---|---|']
    for m in ('1.7B','8B','14B'):
        a=T['private'][m]['cascade']
        for k,b in T['private'][m].items():
            if k!='cascade':sec.append(f"| {m} | {k} | {a['correct']} / {b['correct']} | {interval(b['agentroute_accuracy_difference'],b['paired_question_bootstrap_95'])} | {b['holm_p']:.4f} | {a['mean_tokens']:.1f} / {b['mean_tokens']:.1f} |")
    sec+=['## Historical 1.7B shared-question component controls','Each contrast uses its own archived common-question subset. Direction below is control minus AgentRoute for accuracy. Paid aggregation and fixed rounds were deliberate controls in this cohort.',
          '|Dataset|Control|Paired n|Accuracy difference, pp|Holm p as archived|','|---|---|---|---|---|']
    for ds,arms in S['historical_heldout']['study']['ablations'].items():
        for k,r in arms.items():
            pair=r['paired_control_minus_agentroute'];sec.append(f"| {ds} | {k} | {pair['n']} | {100*pair['difference']:+.1f} | {pair['holm_p']:.4f} |")
    sec+=['## Live, transport and fault contrasts','The systems.paired array in evidence/statistics.json gives sender-matched repetitions, each signed difference, its mean and the exploratory sign-flip test where three values exist. Systems.cells retains every accepted cell, including unmatched allocations.']
    (R/'audit/supplementary-tables.md').write_text('\n'.join('\n'+l if l.startswith('#') or (i and l.startswith('|Model') or l.startswith('|Dataset')) else l for i,l in enumerate(sec))+'\n',encoding='utf8')
if __name__=='__main__':main()

