"""Generate the six vector figures from packaged evidence and the executed routing policy."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

root=Path(__file__).resolve().parents[1]
T=json.loads((root/"evidence/paper_tables.json").read_bytes())
M=json.loads((root/"evidence/mechanism.json").read_bytes())
A,D,G,O="#006d77","#9c472a","#4f5d70","#e8f3f2"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.titlelocation":"left","axes.titlesize":11,"pdf.fonttype":42})
def finish(fig,n):
    (root/"figures").mkdir(exist_ok=True)
    fig.savefig(root/"figures"/f"figure{n}.pdf",bbox_inches="tight",pad_inches=.08)
    plt.close(fig)
def clean(ax):
    ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis("off")

fig,ax=plt.subplots(figsize=(9,2.5));clean(ax)
blocks=[("Initial report","Worker sees its\nassigned prompt"),("Select per recipient","Drop same answer;\ngroup and rank peers"),("Revise","Keep own evidence;\nread selected reports"),("Local vote","Latest valid answer;\nplurality + tie-breaks")]
for i,(label,sub) in enumerate(blocks):
    x=.006+i*.252
    ax.add_patch(FancyBboxPatch((x,.33),.224,.41,boxstyle="round,pad=.005",facecolor=O if i==1 else "#f3f4f6",edgecolor=A if i==1 else G))
    ax.text(x+.112,.63,label,ha="center",va="center",weight="bold")
    ax.text(x+.112,.45,sub,ha="center",va="center",fontsize=9)
    if i<3:ax.add_patch(FancyArrowPatch((x+.229,.54),(x+.251,.54),arrowstyle="-|>",mutation_scale=11,color=G))
ax.text(.005,.92,"One selective revision round",weight="bold",fontsize=12)
ax.text(.005,.12,"Fixed rounds in the private-clue and live panels. Held-out shared questions can stop at initial unanimity.",color=G)
finish(fig,1)

fig,axs=plt.subplots(1,2,figsize=(8.1,2.75),layout="constrained")
pos=np.array([[.25,.74],[.75,.74],[.75,.23],[.25,.23]])
for ax,method,title in zip(axs,["dense","cascade"],["Dense","AgentRoute"]):
    clean(ax);ax.set_aspect("equal",adjustable="box");g=M["examples"][method]
    for i,j in g["edges"]:
        ax.add_patch(FancyArrowPatch(pos[i],pos[j],arrowstyle="-|>",mutation_scale=10,
             color=G,connectionstyle="arc3,rad=.15",shrinkA=14,shrinkB=14,linewidth=1.15))
    for i,(x,y) in enumerate(pos):
        ax.add_patch(Circle((x,y),.083,facecolor=A if i in g["owners"] else "#e4e8ec",edgecolor="white",zorder=3))
        ax.text(x,y,str(i),ha="center",va="center",color="white" if i in g["owners"] else "black",weight="bold",zorder=4)
    ax.set_title(f"{title}  ·  {len(g['edges'])} directed deliveries",loc="center")
finish(fig,2)

fig,axes=plt.subplots(1,3,figsize=(9,2.75),layout="constrained")
for ax,link,metric,title in zip(axes,["ordinary","constrained","constrained"],["receiver_ip_bytes_per_offered_query"]*2+["delivery_goodput_queries_per_s"],
                                ["Ordinary link · traffic","Constrained link · traffic","Constrained link · delivery"]):
    rows=[r for r in T["physical"] if r["link"]==link]
    for method,label,color,mark in [("dense","Dense",D,"s"),("agentroute","AgentRoute",A,"o")]:
        vals=[r[metric][method]/(1000 if "bytes" in metric else 1) for r in rows]
        ax.plot([0,1,2],vals,marker=mark,color=color,label=label,linestyle="--" if method=="dense" else "-",linewidth=1.5,markersize=5)
    ax.set_xticks([0,1,2],["4","8","16"]);ax.set_xlabel("Agents");ax.set_title(title)
    ax.set_ylabel("kB / offered query" if "bytes" in metric else "Timely queries / s")
    ax.set_ylim(bottom=-1);ax.grid(axis="y",alpha=.18)
axes[0].legend(frameon=False,fontsize=8)
finish(fig,3)

fig,axes=plt.subplots(1,3,figsize=(9,3.05),sharey=True)
names={"cascade":"AR","dense":"Dense","no_comm":"None","random_matched":"Random","no_dissent_filter":"No filter","no_grouping":"No group","centralized":"Hub"}
offsets={"1.7B":{"random_matched":(-4,-12),"no_grouping":(-10,-14),"dense":(1,-12),"no_dissent_filter":(-15,7)},
         "8B":{"no_grouping":(3,7),"dense":(-13,-13),"cascade":(-16,-12),"no_dissent_filter":(-14,7),"random_matched":(-20,-12)},
         "14B":{"no_dissent_filter":(-30,6),"no_grouping":(7,1),"random_matched":(-15,-12),"centralized":(-15,6)}}
markers=["o","s","x","v","P","D","^"]
colors=[A,D,"#3d4451","#7291b5","#8e5598","#978032","#69794c"]
for ax,m in zip(axes,("1.7B","8B","14B")):
    for k,label in names.items():
        t=T["private"][m][k];x=t["mean_tokens"];y=t["correct"]/144*100;color={"dense":D,"cascade":A}.get(k,G)
        j=list(names).index(k)
        ax.scatter(x,y,c=colors[j],s=38,marker=markers[j],label=label)
    ax.set_title(m+(" · historical" if m=="1.7B" else ""));ax.set_xlabel("Mean inference tokens");ax.grid(axis="y",alpha=.18);ax.margins(x=.26)
axes[0].set_ylabel("Private-clue accuracy (%)");axes[0].set_ylim(0,108)
fig.subplots_adjust(bottom=.31,top=.85,left=.07,right=.98,wspace=.22)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=7,frameon=False,fontsize=8)
finish(fig,4)

fig,(left,right)=plt.subplots(1,2,figsize=(8.6,2.7),layout="constrained")
models=["1.7B","8B","14B"];y=np.arange(3)
for a,metric,title in [(left,"full","Revisions with paths to both owners"),(right,"lost","Initial correct candidate lost at vote")]:
    for m,delta,color,label in [("cascade",-.15,A,"AgentRoute"),("dense",.15,D,"Dense")]:
        vals=[]
        for model in models:
            t=M["by_model"][model][m]["totals"];vals.append(100*t[metric]/t["recipients" if metric=="full" else "eligible"])
        a.barh(y+delta,vals,height=.27,color=color,label=label)
    a.set_yticks(y,models);a.invert_yaxis();a.set_xlim(0,105 if metric=="full" else 55);a.set_xlabel("Share of eligible observations (%)");a.set_title(title);a.grid(axis="x",alpha=.15)
right.legend(frameon=False,fontsize=8,loc="lower right");finish(fig,5)

fig,(left,right)=plt.subplots(1,2,figsize=(8.8,2.7),layout="constrained",gridspec_kw={"width_ratios":[1.15,1]})
for i,m in enumerate(models):
    t=T["private"][m]["no_dissent_filter"];lo,hi=sorted(-100*v for v in t["paired_question_bootstrap_95"])
    left.plot([lo,hi],[i,i],color=A,lw=2);left.scatter(-100*t["agentroute_accuracy_difference"],i,c=A,zorder=3)
left.set_yticks(y,models);left.invert_yaxis();left.set_ylim(2.45,-.45);left.axvline(0,color=G,ls="--",lw=1)
left.set_title("Retaining same-answer groups");left.set_xlabel("Accuracy change (percentage points)");left.grid(axis="x",alpha=.15)
for i,m in enumerate(models):
    t=M["omitted_owner_edges"][m];alln=sum(t.values());same=t["same_answer"]/alln*100
    right.barh(i,same,color=A,height=.43);right.barh(i,100-same,left=same,color="#b8c2ca",height=.43)
    right.text(same*.5,i,f"{same:.0f}%",ha="center",va="center",color="white",fontsize=8)
right.set_yticks(y,models);right.invert_yaxis();right.set_xlim(0,100);right.set_xlabel("Share of omitted owner-to-worker edges (%)");right.set_title("Removed by agreement (teal) or grouping")
finish(fig,6)
