"""Scientific static figures; uncertainty units and missing usage are explicit."""
import json,os
from pathlib import Path
BASE=Path(__file__).resolve().parent.parent;OUT=BASE/'outputs/agentroute_compact_v11'
os.environ['MPLCONFIGDIR']=str(BASE/'work/matplotlib-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from report_compact import NAMES,ORDER,read
def main():
    plots=OUT/'plots';plots.mkdir(exist_ok=True);statepath=Path(read(OUT/'latest_run.json')['session']);root=statepath.parent/'raw_export/project'
    stats=read(root/'results/primary_statistics.json')['summaries'];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(12,5.5),layout='constrained');y=np.arange(len(ORDER));color=['#146B84' if m=='cascade' else '#697780' for m in ORDER]
    values=np.array([100*stats[m]['accuracy'] for m in ORDER]);lower=np.array([100*stats[m]['accuracy_wilson_ci95'][0] for m in ORDER]);upper=np.array([100*stats[m]['accuracy_wilson_ci95'][1] for m in ORDER])
    ax[0].barh(y,values,color=color,alpha=.85);ax[0].errorbar(values,y,xerr=[values-lower,upper-values],fmt='none',ecolor='#172B36',capsize=3)
    labels=[f'{NAMES[m]} (n={stats[m]["n"]})'+(' *' if stats[m]['n']<100 else '') for m in ORDER]
    ax[0].set_yticks(y,labels);ax[0].invert_yaxis();ax[0].set_xlim(0,100);ax[0].set_xlabel('Accuracy (%) — Wilson 95% interval');ax[0].set_title('First attempts; failures retained')
    for i,m in enumerate(ORDER):
        total=stats[m]['total_tokens']
        if total is None:ax[1].text(.02,i,'Unknown interrupted usage',transform=ax[1].get_yaxis_transform(),va='center',color='#9A4429')
        else:ax[1].barh(i,total/stats[m]['n'],color=color[i],alpha=.85)
    ax[1].set_yticks(y,labels);ax[1].invert_yaxis();ax[1].set_xlabel('Mean online model tokens per observed question');ax[1].set_title('Includes worker, router and aggregate calls')
    fig.suptitle('Qwen3-1.7B · selected MMLU panel · seed 17\n* Incomplete panel; method means are not paired comparisons',fontsize=13)
    fig.savefig(plots/'quality_and_tokens.png',dpi=180);fig.savefig(plots/'quality_and_tokens.svg');plt.close(fig)
    groups=read(OUT/'TRANSPORT_AGGREGATES.json');fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,mode in enumerate(['ordinary','constrained']):
        for col,n in enumerate([4,8,16]):
            axis=axes[row,col]
            for method,c in [('cascade','#146B84'),('dense','#CC6F39')]:
                records=sorted([r for r in groups if r['source_scope']=='development_scaling' and r['mode']==mode and r['agents']==n and r['method']==method],key=lambda r:r['offered_qps'])
                x=[r['offered_qps'] for r in records];mean=[r['delivery_slo_cohort_qps']['mean'] for r in records];lo=[r['delivery_slo_cohort_qps']['min'] for r in records];hi=[r['delivery_slo_cohort_qps']['max'] for r in records]
                axis.plot(x,mean,'o-',color=c,label=NAMES[method]);axis.fill_between(x,lo,hi,color=c,alpha=.18)
            axis.set_title(f'{n} actors · {mode}');axis.set_xlabel('Configured offered load (queries/s)');axis.set_ylabel('Delivery-SLO completions/s');axis.set_ylim(bottom=0);axis.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('CPU transport replay · 57/72 repetitions · 1–3 repeats per point\nSynthetic scaling at 8/16 actors; shading: observed range, not confidence intervals',fontsize=13)
    fig.savefig(plots/'transport_scaling.png',dpi=180);fig.savefig(plots/'transport_scaling.svg');plt.close(fig)
    (plots/'PLOT_NOTES.md').write_text('Accuracy intervals use observed first attempts. Incomplete panels are marked. Token bars with unknown usage are omitted. Replay bands show run ranges, not confidence intervals; low-count tails are weak. No quality-adjusted replay goodput is claimed.\n')
    print(plots)
if __name__=='__main__':main()
