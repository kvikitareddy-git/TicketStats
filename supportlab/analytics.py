"""Project 1: support operations analytics, SQL, EDA and A/B evaluation."""
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import DATA, ROOT, generate

REPORTS = ROOT/"reports"/"analytics"

def clean(raw):
    df=raw.copy()
    df["opened_at"]=pd.to_datetime(df["opened_at"],errors="coerce")
    df["resolution_hours"]=pd.to_numeric(df["resolution_hours"],errors="coerce")
    df=df.drop_duplicates(subset="ticket_id")
    df=df.dropna(subset=["opened_at","product","priority","resolution_hours","group","sla_hours"])
    df=df.loc[(df.resolution_hours>=0)&(df.sla_hours>0)].copy()
    df["sla_breach"]=df.resolution_hours>df.sla_hours
    return df

def ab_test(df, seed=42):
    a=df.loc[df["group"]=="control","resolution_hours"].to_numpy()
    b=df.loc[df["group"]=="assisted","resolution_hours"].to_numpy()
    if min(len(a),len(b))<2: raise ValueError("At least two observations per group required.")
    # Difference is assisted minus control, lower is better.
    diff=float(b.mean()-a.mean())
    test=stats.ttest_ind(b,a,equal_var=False)
    conf=test.confidence_interval(confidence_level=.95)
    return {"control_n":len(a),"assisted_n":len(b),"control_mean_hours":float(a.mean()),
            "assisted_mean_hours":float(b.mean()),"difference_hours":diff,
            "welch_p_value":float(test.pvalue),"ci95_hours":[float(conf.low),float(conf.high)],
            "relative_change_pct":float(100*diff/a.mean())}

def analyze(raw=None, export=True):
    if raw is None:
        if not (DATA/"support_tickets.csv").exists(): generate()
        raw=pd.read_csv(DATA/"support_tickets.csv")
    df=clean(raw)
    trial=ab_test(df)
    with sqlite3.connect(":memory:") as con:
        df.rename(columns={"group":"workflow_group"}).to_sql("tickets",con,index=False)
        queries=(ROOT/"sql/support_metrics.sql").read_text().split(";")
        # A comment contains no semicolon within a statement except the introductory comment.
        queries=[q.strip() for q in queries if "SELECT" in q.upper()]
        results=[pd.read_sql_query(q,con) for q in queries]
    products,weekly,categories,composition=results
    result={"raw_rows":len(raw),"clean_rows":len(df),"removed_rows":len(raw)-len(df),
            "sla_breach_pct":float(df.sla_breach.mean()*100),"median_resolution_hours":float(df.resolution_hours.median()),
            "top_category":str(categories.iloc[0].category),"ab_test":trial}
    if export:
        REPORTS.mkdir(parents=True,exist_ok=True)
        for label,frame in zip(["product_metrics","weekly_volume","category_mix","experiment_composition"],results):
            frame.to_csv(REPORTS/f"{label}.csv",index=False)
        (REPORTS/"metrics.json").write_text(json.dumps(result,indent=2))
        fig,ax=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
        colors=["#be2532","#263b50","#4c8d8f","#d68d42","#7890a1"]
        prod=products.sort_values("sla_breach_pct")
        ax[0].barh(prod["product"],prod["sla_breach_pct"],color=colors[:len(prod)])
        ax[0].set_title("SLA breaches by product"); ax[0].set_xlabel("Tickets breaching demo target (%)")
        ax[0].set_xlim(0,100); ax[0].grid(axis="x",alpha=.18)
        vals=[trial["control_mean_hours"],trial["assisted_mean_hours"]]
        ax[1].bar(["Control","AI-assisted"],vals,color=["#263b50","#be2532"])
        ax[1].set_title("Simulated A/B trial"); ax[1].set_ylabel("Mean resolution time (hours)")
        for i,v in enumerate(vals): ax[1].text(i,v+.8,f"{v:.1f} h",ha="center")
        ax[1].set_ylim(0,max(vals)*1.22)
        fig.suptitle("Support operations | synthetic demonstration",fontsize=14,fontweight="bold")
        fig.savefig(REPORTS/"dashboard.png",dpi=150); plt.close(fig)
        fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained")
        dates=pd.to_datetime(weekly.week)
        ax.plot(dates,weekly.tickets,marker="o",label="Weekly tickets",color="#263b50")
        ax.plot(dates,weekly.rolling_4_week_avg,ls="--",label="4-week rolling mean",color="#be2532")
        ax.set_title("Weekly ticket volume"); ax.set_ylabel("Tickets"); ax.legend(); ax.grid(alpha=.18)
        fig.autofmt_xdate(); fig.savefig(REPORTS/"weekly_volume.png",dpi=150); plt.close(fig)
        (REPORTS/"findings.md").write_text(f"""# Findings — synthetic data only

- Removed **{result['removed_rows']}** invalid, incomplete, or duplicated rows from {result['raw_rows']} raw records.
- **{result['sla_breach_pct']:.1f}%** of retained tickets breach the illustrative SLA thresholds.
- The most common category is **{result['top_category']}**. Review category and product summaries before recommending workflow changes.
- Assisted minus control mean resolution time: **{trial['difference_hours']:.2f} hours** (95% CI {trial['ci95_hours'][0]:.2f} to {trial['ci95_hours'][1]:.2f}; Welch p = {trial['welch_p_value']:.3g}).
- H0: equal population means; two-sided alpha = 0.05. The generator embeds an assisted-workflow effect deliberately. These results validate the analysis, **not real-world AI effectiveness**.

In a real trial, pre-register the primary metric and minimum detectable effect, check randomization balance and missingness, cluster assignment by operator/team where needed, and monitor quality and customer satisfaction as guardrails. Correlations do not prove causality.
""")
    return result

if __name__=="__main__":
    print(json.dumps(analyze(),indent=2))
