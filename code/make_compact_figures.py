#!/usr/bin/env python3
"""Generate every compact manuscript figure from archived CSV results."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures_compact"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 7.2, "axes.labelsize": 7.2,
    "axes.titlesize": 7.4, "legend.fontsize": 6.3, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": .22, "grid.linewidth": .45,
})
COL = {"Median":"#8c8c8c", "Ridge":"#4472c4", "RandomForest":"#70ad47",
       "ExtraTrees":"#ed7d31", "ContextExtraTrees":"#8c8c8c",
       "PersonalizedExtraTrees":"#4472c4", "EdgeMLP":"#70ad47",
       "CountSAGE":"#c55a11", "EnergySAGE":"#7030a0",
       "ShuffledEnergySAGE":"#a5a5a5"}

def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)

# Fig. 1: study design, drawn natively so all labels stay editable in source.
fig, ax = plt.subplots(figsize=(7.08, 1.42)); ax.axis("off")
boxes = [(0.01,"Raw sessions\nWorkplace + ACN"),(0.21,"Availability gate\narrival | user | 5 min | oracle"),
         (0.43,"Train-only pipeline\npreprocess | history | graph"),(0.65,"Deployment tests\nfuture | entities | rolling"),
         (0.85,"Evidence gates\nerror | tails | intervals")]
for x,t in boxes:
    ax.add_patch(plt.Rectangle((x,.27),.14,.47,fc="#f3f6fb",ec="#365f91",lw=.8))
    ax.text(x+.07,.505,t,ha="center",va="center",fontsize=6.8)
for x in [.15,.35,.57,.79]: ax.annotate("",(x+.055,.505),(x,.505),arrowprops=dict(arrowstyle="->",lw=.8))
ax.text(.5,.08,"Post-session variables quantify an oracle ceiling; test rows, links, and targets never enter training.",ha="center",fontsize=6.7)
save(fig,"fig1_workflow.pdf")

# Fig. 2: conventional models under deployment protocols.
d=pd.read_csv(ROOT/"results/model_protocol_results.csv")
fig,axs=plt.subplots(1,2,figsize=(7.08,1.46),sharey=False)
for ax,(dataset,protos) in zip(axs,[("Workplace-Norms",["random_session","chronological","unseen_user","unseen_station"]),("ACN-Static",["random_session","chronological","unseen_station"]) ]):
    q=d[(d.dataset==dataset)&(d.tier=="arrival_context")]
    for m in ["Median","Ridge","RandomForest","ExtraTrees"]:
        g=q[q.model==m].groupby("protocol").rmse_kwh.agg(["mean","std"])
        y=[g.loc[p,"mean"] if p in g.index else np.nan for p in protos]
        e=[(0 if np.isnan(g.loc[p,"std"]) else g.loc[p,"std"]) if p in g.index else 0 for p in protos]
        ax.errorbar(range(len(protos)),y,yerr=e,marker="o",ms=3,lw=1,label=m.replace("RandomForest","RF").replace("ExtraTrees","ET"),color=COL[m],capsize=2)
    ax.set_xticks(range(len(protos)),[p.replace("random_session","Random").replace("chronological","Future").replace("unseen_user","New user").replace("unseen_station","New station") for p in protos],rotation=20,ha="right")
    ax.set_title("(a) Workplace" if dataset.startswith("Work") else "(b) ACN-Data"); ax.set_ylabel("RMSE (kWh)")
axs[0].legend(ncol=2,frameon=False,loc="upper left")
save(fig,"fig2_protocols.pdf")

# Fig. 3: legal information over decision time.
d=pd.read_csv(ROOT/"results/decision_time_results.csv")
fig,axs=plt.subplots(1,2,figsize=(7.08,1.42))
for ax,dataset,tiers,labels in [(axs[0],"Workplace-Norms",["arrival_context","arrival_personalized","post_session_oracle"],["Arrival","+ user","Oracle"]),(axs[1],"ACN-Static",["arrival_context","early_5min","post_session_oracle"],["Arrival","+ 5 min","Oracle"])]:
    q=d[(d.dataset==dataset)&(d.model=="ExtraTrees")]
    for p,lab,c in [("random_session","Random","#4472c4"),("chronological","Future","#c55a11"),("unseen_user" if dataset.startswith("Work") else "unseen_station","New entity","#70ad47")]:
        g=q[q.protocol==p].groupby("tier").rmse_kwh.mean()
        ax.plot(labels,[g.get(t,np.nan) for t in tiers],marker="o",lw=1.3,label=lab,color=c)
    ax.axvspan(1.66,2.34,color="#f4cccc",alpha=.45)
    ax.set_title("(a) Workplace" if dataset.startswith("Work") else "(b) ACN-Data"); ax.set_ylabel("RMSE (kWh)")
    axs[0].set_ylim(0, 4.25)
axs[0].legend(ncol=2, loc="upper left", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=5.6)
#axs[0].legend(frameon=False,ncol=3,loc="upper center")
save(fig,"fig3_decision_time.pdf")

# Fig. 4: graph model performance and falsification deltas.
g=pd.read_csv(ROOT/"results_graph/graph_protocol_results.csv")
models=["PersonalizedExtraTrees","EdgeMLP","CountSAGE","EnergySAGE","ShuffledEnergySAGE"]
protos=["random_session","chronological","unseen_user","unseen_station"]
fig,axs=plt.subplots(1,2,figsize=(7.08,2.5))
x=np.arange(len(protos)); w=.15
for j,m in enumerate(models):
    z=g[g.model==m].groupby("protocol").rmse_kwh.agg(["mean","std"])
    axs[0].bar(x+(j-2)*w,[z.loc[p,"mean"] for p in protos],w,yerr=[z.loc[p,"std"] for p in protos],label=m.replace("PersonalizedExtraTrees","User ET").replace("ShuffledEnergySAGE","ShuffleSAGE"),color=COL[m],capsize=1)
axs[0].set_xticks(x,["Random","Future","New user","New station"],rotation=18,ha="right"); axs[0].set_ylabel("RMSE (kWh)"); axs[0].set_title("(a) Controlled model comparison")
s=pd.read_csv(ROOT/"results_graph/graph_cluster_paired_significance.csv")
q=s[s.protocol=="chronological"].copy()
if len(q):
    q["comparison"] = q["model_a"] + " - " + q["model_b"]
    labelcol="comparison"
    eff="mean_absolute_error_difference_kwh"
    lo="cluster_bootstrap_ci95_lower_kwh"; hi="cluster_bootstrap_ci95_upper_kwh"
    q=q.iloc[:4]
    axs[1].errorbar(q[eff],range(len(q)),xerr=[q[eff]-q[lo],q[hi]-q[eff]],fmt="o",color="#365f91",capsize=2)
    short={"CountSAGE - EdgeMLP":"CountSAGE - MLP", "CountSAGE - PersonalizedExtraTrees":"CountSAGE - User ET", "EnergySAGE - CountSAGE":"Energy - Count", "EnergySAGE - ShuffledEnergySAGE":"Energy - Shuffle"}
    axs[1].set_yticks(range(len(q)),[short.get(str(v),str(v)) for v in q[labelcol]])
axs[1].axvline(0,color="black",lw=.7); axs[1].set_xlabel("Paired MAE difference (kWh)"); axs[1].set_title("(b) Future claim gates (95% CI)")
axs[0].set_ylim(0, 3.8)
axs[0].legend(ncol=3,frameon=False,fontsize=5.6)
fig.tight_layout()
save(fig,"fig4_graph_audit.pdf")

# Fig. 5: rolling-origin RMSE and underforecast tail.
r=pd.read_csv(ROOT/"results_rolling/rolling_origin_results.csv")
fig,axs=plt.subplots(1,2,figsize=(7.08,1.44))
for m in ["ContextExtraTrees","PersonalizedExtraTrees","CountSAGE","EnergySAGE"]:
    z=r[r.model==m].groupby("fold").agg(rmse=("rmse_kwh","mean"),tail=("q95_underforecast_kwh","mean"))
    lab=m.replace("ContextExtraTrees","Context ET").replace("PersonalizedExtraTrees","User ET")
    axs[0].plot(z.index,z["rmse"],marker="o",ms=3,lw=1,label=lab,color=COL[m]); axs[1].plot(z.index,z["tail"],marker="o",ms=3,lw=1,label=lab,color=COL[m])
for ax in axs: ax.set_xlabel("Future block"); ax.set_xticks(range(1,7))
axs[0].set_ylabel("RMSE (kWh)"); axs[1].set_ylabel("95th-percentile underforecast (kWh)"); axs[0].set_title("(a) Point error"); axs[1].set_title("(b) Operational tail")
axs[0].legend(ncol=2,frameon=False)
save(fig,"fig5_rolling.pdf")

# Fig. 6: calibration curves.
c=pd.read_csv(ROOT/"results/conformal_calibration.csv")
fig,ax=plt.subplots(figsize=(3.5,1.62))
for (ds,p),z in c.groupby(["dataset","protocol"]):
    ax.plot(z.nominal_coverage,z.empirical_coverage,marker="o",ms=3,lw=1,label=("Work" if ds.startswith("Work") else "ACN")+" / "+("future" if p=="chronological" else "new entity"))
ax.plot([.45,.96],[.45,.96],"k--",lw=.7,label="ideal"); ax.set(xlabel="Nominal coverage",ylabel="Empirical coverage",xlim=(.47,.92),ylim=(.35,1.0)); ax.legend(frameon=False,fontsize=5.8)
save(fig,"fig6_calibration.pdf")

# Fig. 7: graph-history and relationship diagnostics.
c=pd.read_csv(ROOT/"results_graph/cold_start_summary.csv"); f=pd.read_csv(ROOT/"results_graph/relationship_familiarity_summary.csv")
fig,axs=plt.subplots(1,2,figsize=(7.08,1.48))
keep=["ContextExtraTrees","PersonalizedExtraTrees","CountSAGE","EnergySAGE"]
for m in keep:
    z=c[c.model==m]; axs[0].plot(z.user_history_bin,z.rmse_kwh,marker="o",ms=3,lw=1,label=m.replace("ContextExtraTrees","Context ET").replace("PersonalizedExtraTrees","User ET"),color=COL[m])
rels=["familiar_pair","new_pair_known_nodes","unseen_user_known_station","known_user_unseen_station","both_unseen"]
for m in ["PersonalizedExtraTrees","CountSAGE"]:
    z=f[f.model==m].set_index("relationship_stratum"); axs[1].plot(range(len(rels)),[z.loc[t,"rmse_kwh"] for t in rels],marker="o",ms=3,lw=1,label=m.replace("PersonalizedExtraTrees","User ET"),color=COL[m])
axs[0].set_title("(a) User-history strata"); axs[0].set_ylabel("RMSE (kWh)"); axs[0].set_xlabel("Prior sessions")
axs[1].set_title("(b) Relationship novelty"); axs[1].set_ylabel("RMSE (kWh)"); axs[1].set_xticks(range(len(rels)),["Pair seen","New pair","New user","New station","Both new"],rotation=22,ha="right")
axs[0].legend(ncol=2,frameon=False); axs[1].legend(frameon=False)
save(fig,"fig7_cold_relationship.pdf")

# Fig. 8: target-stratified RMSE and bias.
t=pd.read_csv(ROOT/"results_graph/target_strata_summary.csv")
strata=["at_or_below_q50","q50_to_q75","q75_to_q90","above_q90"]
fig,axs=plt.subplots(1,2,figsize=(7.08,2.05))
for m in ["PersonalizedExtraTrees","CountSAGE"]:
    z=t[t.model==m].set_index("training_target_stratum"); lab=m.replace("PersonalizedExtraTrees","User ET")
    axs[0].plot(range(4),[z.loc[s,"rmse_kwh"] for s in strata],marker="o",lw=1.2,label=lab,color=COL[m]); axs[1].plot(range(4),[z.loc[s,"mean_bias_pred_minus_actual_kwh"] for s in strata],marker="o",lw=1.2,label=lab,color=COL[m])
for ax in axs: ax.set_xticks(range(4),["<=q50","q50-75","q75-90",">q90"]); ax.set_xlabel("Actual energy stratum")
axs[0].set_ylabel("RMSE (kWh)"); axs[1].set_ylabel("Bias: prediction - actual (kWh)"); axs[1].axhline(0,color="black",lw=.7); axs[0].set_title("(a) Conditional error"); axs[1].set_title("(b) High-energy underforecast")
axs[0].legend(frameon=False)
save(fig,"fig8_target_strata.pdf")

print(f"wrote 8 figures to {OUT}")
