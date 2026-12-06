"""Đánh giá lại độc lập 20 best.pt của ablation trên ngân hàng kiểm thử đã khóa và so với test_best_raw.csv."""
import sys, json, hashlib, zipfile, tempfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"src"))
from star_ris_rsma.checkpoints import load_checkpoint
from star_ris_rsma.config import ExperimentConfig
from star_ris_rsma.env import StarRisRsmaEnv
from star_ris_rsma.experiment import evaluate_policy_on_bank
from star_ris_rsma.scenario_bank import ScenarioBank
out=[]
for d in sorted((ROOT/"artifacts/ablation_no_decoder/kaggle_outputs").iterdir()):
    job=d.name; inner=d/job
    if not (inner/"best.pt").exists(): continue
    prov=json.load(open(inner/"KAGGLE_JOB_PROVENANCE.json")); method=prov["method"]; n=int(prov["n_ris"]); seed=int(prov["seed"])
    zips=list(d.glob("*.zip")); zsha=hashlib.sha256(zips[0].read_bytes()).hexdigest() if zips else None
    # sha của best.pt trong zip (member) và trên đĩa
    member_sha=None
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            m=[x for x in z.namelist() if x.endswith("/best.pt") or x=="best.pt"][0]; member_sha=hashlib.sha256(z.read(m)).hexdigest()
    disk_sha=hashlib.sha256((inner/"best.pt").read_bytes()).hexdigest()
    cfg=ExperimentConfig.from_yaml(ROOT/f"configs/v3/ablation_v6_no_decoder_n{n}.yaml")
    bank=ScenarioBank.load(ROOT/f"artifacts/scenario_banks/N{n}_test.npz")
    env=StarRisRsmaEnv(cfg, seed)
    agent,_=load_checkpoint(inner/"best.pt", method, env.observation_dim, env.action_dim, cfg, "cpu")
    rows=evaluate_policy_on_bank(agent, method, cfg, bank, seed).sort_values("scenario")
    ref=pd.read_csv(inner/"test_best_raw.csv").sort_values("scenario")
    diff=float(np.max(np.abs(rows.sum_rate.to_numpy()-ref.sum_rate.to_numpy())))
    flips=int((rows.all_qos.astype(bool).to_numpy()!=ref.all_qos.astype(bool).to_numpy()).sum())
    rec=dict(job=job, method=method, n_ris=n, seed=seed, archive_sha256=zsha, best_pt_sha256_in_archive=member_sha, best_pt_sha256_on_disk=disk_sha,
             sha_match=(member_sha==disk_sha), test_bank_checksum=bank.checksum(), reeval_mean_sum_rate=float(rows.sum_rate.mean()),
             published_mean_sum_rate=float(ref.sum_rate.mean()), max_abs_diff_per_scenario=diff, all_qos_flips=flips, reeval_all_qos=float(rows.all_qos.astype(float).mean()))
    out.append(rec); print(f"{job}: diff={diff:.2e} flips={flips} sha_match={rec['sha_match']}", flush=True)
json.dump(out, open(str(ROOT/"results/ablation_no_decoder/ABLATION_CHECKPOINT_REEVAL.json"),"w"), indent=1)
print("DONE", len(out))
