import json, csv, shutil, sys, statistics as st
from pathlib import Path
S = Path(sys.argv[1]); R = Path(sys.argv[2])
OUT = S/"kaggle_ablation/outputs"; DL = S/"drive_dl"; KO = R/"artifacts/ablation_no_decoder/kaggle_outputs"
# 1. copy manual (drive) jobs into scratchpad outputs
for d in sorted(DL.iterdir()):
    if not d.is_dir(): continue
    dst = OUT/d.name; dst.mkdir(exist_ok=True)
    shutil.copytree(d/d.name, dst/d.name, dirs_exist_ok=True)
    shutil.copy2(DL/f"{d.name}.zip", dst/f"{d.name}.zip")
# 2. mirror every job dir into repo kaggle_outputs
for d in sorted(OUT.iterdir()):
    if d.is_dir() and (d/d.name/"summary.json").exists():
        shutil.copytree(d, KO/d.name, dirs_exist_ok=True)
# 3. rebuild tables
V6 = {("td3",32):(16.326,0.293,0.9898),("ddpg",32):(16.852,0.117,0.993),("ppo",32):(15.466,2.304,0.9916),("td3",128):(20.920,0.076,0.9996)}
per = R/"artifacts/ablation_no_decoder/TABLE_NO_DECODER_PER_SEED.csv"
old = list(csv.DictReader(per.open()))
cpu = [r for r in old if r["device"]!="Kaggle Tesla T4"]
rows = []
for d in sorted(KO.iterdir()):
    sj = d/d.name/"summary.json"
    if not sj.exists(): continue
    s = json.load(sj.open()); p = json.load((d/d.name/"KAGGLE_JOB_PROVENANCE.json").open())
    b = s["checkpoints"]["best"]; i = s["checkpoints"]["initial"]
    dev = s["timing"]["training"]["device_name"]; assert dev=="Tesla T4", (d.name, dev)
    rows.append(dict(method=s["method"], n_ris=p["n_ris"], seed=s["seed"], variant="no_decoder_physical_v3",
        device="Kaggle Tesla T4", best_sum_rate=round(b["sum_rate_mean"],4), best_all_qos=round(b["all_qos_mean"],4),
        best_qos_fraction=round(b["qos_fraction_mean"],5), initial_sum_rate=round(i["sum_rate_mean"],4),
        test_bank_checksum=s["test_bank_checksum"][:16], config_sha256=p["config_sha256"][:16], git_commit=p["git_commit"],
        train_minutes=round(s["train_seconds"]/60,1), run_mode=p.get("run_mode","batch")))
order = {"td3":0,"ddpg":1,"ppo":2}
rows.sort(key=lambda r:(r["n_ris"],order[r["method"]],r["seed"]))
for r in cpu: r.setdefault("run_mode","local")
fields = list(rows[0].keys())
with per.open("w",newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows); w.writerows(cpu)
# summary
summ = []
groups = {}
for r in rows+cpu:
    groups.setdefault((r["method"],int(r["n_ris"]),r["device"]),[]).append(r)
for (m,n,dev),g in sorted(groups.items(), key=lambda kv:(kv[0][1],order[kv[0][0]],kv[0][2])):
    v=[float(r["best_sum_rate"]) for r in g]; q=[float(r["best_all_qos"]) for r in g]
    v6=V6[(m,n)]; mean=st.mean(v)
    summ.append(dict(method=m,n_ris=n,device=dev,seeds=len(v),no_decoder_mean=round(mean,3),no_decoder_sd=round(st.stdev(v),3),
        no_decoder_all_qos=round(st.mean(q),4),v6_mean=v6[0],v6_sd=v6[1],v6_all_qos=v6[2],drop_percent=round(100*(1-mean/v6[0]),1)))
sp = R/"artifacts/ablation_no_decoder/TABLE_NO_DECODER_SUMMARY.csv"
with sp.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
print(open(per).read()); print(open(sp).read())
