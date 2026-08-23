import json, statistics as st, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os, sys
# Reads the run outputs and rewrites every figure in report/figures/.
#   python report/make_report_figures.py [run_dir]
# run_dir must contain results/ (and, from stage 1, artifacts/).
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D=sys.argv[1] if len(sys.argv)>1 else ROOT
OUT=os.path.join(ROOT,"report","figures")
os.makedirs(OUT,exist_ok=True)
rows=json.load(open(os.path.join(D,"results","eval_rows_main.json")))
G=json.load(open(os.path.join(D,"results","geometry_main.json")))
I=json.load(open(os.path.join(D,"results","interference_main.json")))
M=json.load(open(os.path.join(D,"results","matched_effective_alpha_main.json")))

SURF="#fcfcfb"; INK="#0b0b0b"; INK2="#52514e"; GRID="#dcdbd6"
C={"raw":"#2a78d6","norm":"#eb6834","denoise_ocd[l2gauss]":"#1baf7a",
   "denoise_ocd[lora]":"#eda100","denoise_ocd[lmc]":"#4a3aa7","clean":"#0b0b0b"}
LBL={"raw":"raw  h+αv","norm":"norm-preserving","denoise_ocd[l2gauss]":"OCD [l2_gauss]",
     "denoise_ocd[lora]":"OCD [LoRA on own MLP]","denoise_ocd[lmc]":"OCD [LM-constrained]"}
ALPHAS=[0.5,1.0,2.0,3.0,4.0,6.0]
SAEV=[v for v in {r["vector"] for r in rows} if v.startswith("sae:")]

def style(ax, xlab, ylab, title):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.8, alpha=0.9); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    for s in ("left","bottom"): ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel(xlab, color=INK2, fontsize=10)
    ax.set_ylabel(ylab, color=INK2, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11.5, loc="left", pad=10)

def agg(m, a, key, vecs=None, fn=st.mean):
    sub=[r for r in rows if r["method"]==m and r["alpha"]==a and (vecs is None or r["vector"] in vecs)]
    return fn([r[key] for r in sub]) if sub else None

# ---------------- fig 1: Pareto with a shared probe -------------------------
fig,ax=plt.subplots(figsize=(7.2,5.6),dpi=170); fig.patch.set_facecolor(SURF)
for m in ["raw","norm","denoise_ocd[l2gauss]","denoise_ocd[lora]","denoise_ocd[lmc]"]:
    xs=[agg(m,a,"dist_2",SAEV) for a in ALPHAS]
    ys=[agg(m,a,"concept_sae_mean",SAEV) for a in ALPHAS]
    ax.plot(xs,ys,"-o",lw=2,ms=8,color=C[m],label=LBL[m],mec=SURF,mew=1.4,zorder=3)
    for a,x,y in zip(ALPHAS,xs,ys):
        if a in (0.5,6.0):
            ax.annotate(f"α={a:g}",(x,y),fontsize=7.5,color=C[m],
                        textcoords="offset points",
                        xytext=((7,-2) if a==0.5 else (-4,10)))
cx=st.mean([r["dist_2"] for r in rows if r["method"]=="clean" and r["vector"] in SAEV])
cy=st.mean([r["concept_sae_mean"] for r in rows if r["method"]=="clean" and r["vector"] in SAEV])
ax.scatter([cx],[cy],marker="*",s=260,color=INK,zorder=5,label="no steering")
ax.set_ylim(6.4, 19.2)
style(ax,"lexical diversity of the continuation (distinct-2)  →  more fluent",
      "target SAE feature activation in the generated text  →  more concept",
      "Fluency–concept trade-off, 6 held-out SAE directions")
leg=ax.legend(fontsize=8.5,frameon=False,loc="upper center",bbox_to_anchor=(0.5,-0.13),ncol=3,columnspacing=1.4,handletextpad=0.5); [t.set_color(INK2) for t in leg.get_texts()]
ax.annotate("better",(0.955,0.955),xycoords="axes fraction",fontsize=9,color=INK2,ha="right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_pareto.png"); plt.close(fig)

# ---------------- fig 2: effective alpha ------------------------------------
fig,ax=plt.subplots(figsize=(6.4,4.6),dpi=170); fig.patch.set_facecolor(SURF)
gm={}
for g in G:
    gm.setdefault(g["method"],{}).setdefault(g["alpha"],[]).append(g["effective_alpha"])
ax.plot([0,6],[0,6],"--",lw=1.2,color=GRID,zorder=1)
ax.annotate("requested = effective",(6,6),fontsize=8,color=INK2,
            textcoords="offset points",xytext=(-96,6))
for m,c,l,w,z in [("raw","#2a78d6","raw  (and OCD — they coincide exactly)",7,2),
                  ("norm","#eb6834","norm-preserving",2,3),
                  ("denoise_naive[l2gauss]","#1baf7a","naive denoiser [l2_gauss]",2,3),
                  ("denoise_ocd[l2gauss]","#4a3aa7","OCD [l2_gauss]",2,4)]:
    if m not in gm: continue
    xs=sorted(gm[m]); ys=[st.mean(gm[m][a]) for a in xs]
    if w>3:
        ax.plot(xs,ys,"-",lw=w,color=c,alpha=0.35,label=l,zorder=z,solid_capstyle="round")
    else:
        ax.plot(xs,ys,"-o",lw=w,ms=8,color=c,label=l,mec=SURF,mew=1.4,zorder=z)
ax.annotate("saturates at 0.83",(6,0.83),fontsize=8,color="#eb6834",
            textcoords="offset points",xytext=(-92,-14))
style(ax,"requested α  (units of E‖h‖)","effective α  =  ⟨h*−h, v̂⟩ / E‖h‖",
      "How much steering actually survives the intervention")
leg=ax.legend(fontsize=8.5,frameon=False,loc="upper left"); [t.set_color(INK2) for t in leg.get_texts()]
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_effective_alpha.png"); plt.close(fig)

# ---------------- fig 3: perplexity is non-monotone -------------------------
fig,axs=plt.subplots(1,2,figsize=(9.4,3.9),dpi=170); fig.patch.set_facecolor(SURF)
xs=[0.0]+ALPHAS
ppl=[st.median([r["ppl"] for r in rows if r["method"]=="clean"])]+[agg("raw",a,"ppl",None,st.median) for a in ALPHAS]
d2=[st.mean([r["dist_2"] for r in rows if r["method"]=="clean"])]+[agg("raw",a,"dist_2") for a in ALPHAS]
axs[0].plot(xs,ppl,"-o",lw=2,ms=8,color="#2a78d6",mec=SURF,mew=1.4)
axs[0].set_yscale("log")
style(axs[0],"α","perplexity under gpt2-large  (log)","Perplexity is not monotone in α")
axs[0].annotate("degenerate repetition\nis easy to predict",(4.0,ppl[5]),fontsize=8,color=INK2,
                textcoords="offset points",xytext=(-104,26),
                arrowprops=dict(arrowstyle="->",color=INK2,lw=0.9))
axs[1].plot(xs,d2,"-o",lw=2,ms=8,color="#eb6834",mec=SURF,mew=1.4)
style(axs[1],"α","distinct-2 of the continuation","…but lexical diversity is")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_ppl_nonmonotone.png"); plt.close(fig)

# ---------------- fig 4: matched effective alpha ----------------------------
fig,ax=plt.subplots(figsize=(7.0,3.6),dpi=170); fig.patch.set_facecolor(SURF)
groups={}
for t in M: groups.setdefault(t["method"],[]).append(t["ppl_reduction"])
names=sorted(groups,key=lambda k:st.median(groups[k]))
vals=[st.median(groups[k]) for k in names]
cols=["#4a3aa7" if "lmc" in n else "#1baf7a" for n in names]
ax.barh(range(len(names)),vals,color=cols,height=0.55)
ax.axvline(0,color=INK2,lw=1)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names,fontsize=9,color=INK2)
for i,(v,n) in enumerate(zip(vals,names)):
    frac=sum(1 for x in groups[n] if x>0)/len(groups[n])
    ax.annotate(f"{v:,.0f}   ·   {frac:.0%} of matched pairs improve",(0,i),fontsize=8.5,color=INK2,
                textcoords="offset points",xytext=(10,-3),va="center")
ax.set_xlim(min(vals)*1.12, abs(min(vals))*1.05)
style(ax,"median Δ perplexity vs raw steering at equal effective α   (> 0 would be a real gain)","",
      "Falsification test: no variant beats raw at equal effective α")
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_matched_alpha.png"); plt.close(fig)

# ---------------- fig 5: what steering does to features ---------------------
fig,axs=plt.subplots(1,2,figsize=(9.4,3.9),dpi=170); fig.patch.set_facecolor(SURF)
V="sae:2366"
sub={}
for r in I:
    if r["vector"]!=V: continue
    sub.setdefault(r["method"],{})[r["alpha"]]=r
for m,c,l in [("raw","#2a78d6","raw"),("norm","#eb6834","norm-preserving"),
              ("denoise_ocd[l2gauss]","#1baf7a","OCD [l2_gauss]")]:
    if m not in sub: continue
    l0c=sub["clean"][0.0]["l0_pre"]
    xs=[0.0]+sorted(sub[m])
    axs[0].plot(xs,[l0c]+[sub[m][a]["l0_post"] for a in sorted(sub[m])],"-o",lw=2,ms=8,color=c,label=l,mec=SURF,mew=1.4)
    axs[1].plot(xs,[0.0]+[sub[m][a]["n_features_newly_active"] for a in sorted(sub[m])],"-o",lw=2,ms=8,color=c,label=l,mec=SURF,mew=1.4)
l0c=sub["clean"][0.0]["l0_pre"]
axs[0].axhline(l0c,ls="--",lw=1.2,color=GRID)
axs[0].annotate(f"unsteered: {l0c:.0f}",(6.0,l0c),fontsize=8,color=INK2,
                textcoords="offset points",xytext=(-52,6))
style(axs[0],"α","active SAE features per token (L0)","Steering switches a third of the features off")
style(axs[1],"α","unrelated features newly switched on","It switches almost none on (of 24 576)")
axs[1].set_ylim(-0.05,1.0)
leg=axs[0].legend(fontsize=8.5,frameon=False,loc="lower right"); [t.set_color(INK2) for t in leg.get_texts()]
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_features.png"); plt.close(fig)
print("figures written")
