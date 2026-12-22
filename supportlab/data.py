"""Generate reproducible, wholly synthetic support tickets and telemetry."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CAUSES = {
    "disk_pressure": ("RHEL", ["disk full on mount", "filesystem write failed", "volume nearly full", "no space left"]),
    "memory_pressure": ("OpenShift", ["pod OOMKilled", "memory limit exceeded", "container out of memory", "evicted under memory pressure"]),
    "network_dns": ("Kubernetes", ["DNS lookup timeout", "service name does not resolve", "intermittent connection failures", "cluster DNS unavailable"]),
    "image_pull": ("OpenShift", ["ImagePullBackOff", "registry pull denied", "cannot fetch image", "image tag not found"]),
    "automation_failure": ("Ansible", ["playbook task failed", "SSH authentication error", "unreachable inventory host", "missing automation variable"]),
    "healthy": ("RHEL", ["routine status check", "normal service response", "scheduled validation", "successful health probe"]),
}
FEATURES = ["cpu_pct", "memory_pct", "disk_pct", "dns_latency_ms", "packet_loss_pct",
            "image_pull_errors", "automation_errors", "restart_count", "request_latency_ms"]
SEED = 42

def generate(n=3600, seed=SEED, export=True):
    rng = np.random.default_rng(seed)
    categories = np.array(list(CAUSES))
    cause = rng.choice(categories, n, p=[.17,.18,.17,.12,.13,.23])
    day = rng.integers(0, 90, n)
    priority = rng.choice(["P1","P2","P3","P4"], n, p=[.07,.23,.48,.22])
    treatment = rng.choice(["control", "assisted"], n)
    platforms = np.array([CAUSES[c][0] for c in cause])
    text = [f"{rng.choice(CAUSES[c][1])}; {rng.choice(['after update','during peak load','in test environment','reported by operator','during routine monitoring'])}" for c in cause]
    means = {"P1": 20, "P2": 32, "P3": 45, "P4": 58}
    hours = np.maximum(.25, np.array([means[p] for p in priority])+rng.gamma(2,5,n)-np.where(treatment=="assisted", 5,0)+rng.normal(0,8,n))
    # SLA targets are intentionally illustrative, not any organization's SLAs.
    sla = np.array([{"P1":8,"P2":24,"P3":48,"P4":72}[p] for p in priority])
    rows = pd.DataFrame({"ticket_id":[f"T-{i:05d}" for i in range(n)],"opened_at":pd.Timestamp("2026-01-01")+pd.to_timedelta(day,unit="D"),
                         "product":platforms,"category":cause,"priority":priority,"group":treatment,
                         "resolution_hours":hours.round(2),"sla_hours":sla,"ticket_text":text})
    # Deliberately inject quality problems to demonstrate reproducible cleaning.
    raw = rows.copy()
    for col in ["product","priority","resolution_hours"]:
        raw.loc[rng.choice(n, 30, replace=False), col] = np.nan
    raw.loc[rng.choice(n,10,replace=False),"resolution_hours"] = -2
    raw = pd.concat([raw,raw.iloc[:25]],ignore_index=True)
    mean = np.array([31, 40, 38, 20, .3, .25, .2, .5, 90])
    std = np.array([17, 16, 16, 20, 1.1, 1.5, 1.5, 1.4, 65])
    X = rng.normal(mean,std,(n,len(FEATURES)))
    shifts = {
        "disk_pressure":[10,8,45,0,0,0,1,1,60],
        "memory_pressure":[22,43,8,0,0,0,0,5,100],
        "network_dns":[5,4,0,95,7,1,1,1,120],
        "image_pull":[1,1,2,15,1,7,0,3,20],
        "automation_failure":[2,2,3,15,1,0,7,1,20],
        "healthy":[0,0,0,0,0,0,0,0,0]}
    X += np.array([shifts[c] for c in cause])
    X = np.clip(X,0,None); X[:,:3]=np.clip(X[:,:3],0,100); X[:,4]=np.clip(X[:,4],0,100)
    X[:,5:8]=np.rint(X[:,5:8])
    telemetry = pd.DataFrame(X.round(2),columns=FEATURES)
    telemetry.insert(0,"incident_id",rows.ticket_id)
    telemetry["cause"]=cause
    # No target-bearing ticket text nor product is included in telemetry features.
    for col in ["memory_pct","request_latency_ms"]:
        telemetry.loc[rng.choice(n,25,replace=False), col] = np.nan
    if export:
        DATA.mkdir(exist_ok=True)
        raw.to_csv(DATA/"support_tickets.csv",index=False)
        telemetry.to_csv(DATA/"telemetry.csv",index=False)
    return raw, telemetry

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--rows",type=int,default=3600)
    args=p.parse_args()
    if args.rows<100: p.error("use at least 100 rows")
    a,b=generate(args.rows)
    print(f"Generated {len(a)} raw tickets and {len(b)} telemetry records.")
