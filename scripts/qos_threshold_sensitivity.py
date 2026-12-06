"""Xác suất tất cả UE đạt QoS khi ngưỡng R_min thay đổi, tính lại từ 75 điểm lưu best.pt đã phát hành.

Chính sách được huấn luyện với R_min = 0,5 và KHÔNG huấn luyện lại; chỉ tốc độ từng UE trên 1.000 kịch bản
kiểm thử được đánh giá lại trên CPU rồi so với từng ngưỡng. AnalyticalRIS được tính trực tiếp.

python scripts/qos_threshold_sensitivity.py --assets <thư mục chứa 4 zip của release> --output results/physical_v6_full_r2/tables
"""
from __future__ import annotations
import argparse, io, json, sys, tempfile, zipfile
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from star_ris_rsma.checkpoints import load_checkpoint  # noqa: E402
from star_ris_rsma.config import ExperimentConfig  # noqa: E402
from star_ris_rsma.env import StarRisRsmaEnv  # noqa: E402
from star_ris_rsma.experiment import _policy_action  # noqa: E402
from star_ris_rsma.scenario_bank import ScenarioBank  # noqa: E402
from star_ris_rsma.baselines.analytical_ris import analytical_action  # noqa: E402

THRESHOLDS = [0.30, 0.40, 0.45, 0.49, 0.50, 0.55, 0.60, 0.70, 0.80]
METHODS = ["td3", "ddpg", "ppo"]

def member(z, name):
    return next(m for m in z.namelist() if m.replace("\\", "/").split("/")[-1] == name)

def min_rates_policy(agent, method, cfg, bank, seed):
    env = StarRisRsmaEnv(cfg, seed); out = []
    for i in range(len(bank)):
        obs = env.reset(channel=bank.channel(i))
        m = env.evaluate_raw_action(_policy_action(agent, method, obs, deterministic=True))
        out.append(float(np.min(m["user_rates"])))
    return np.asarray(out)

def min_rates_analytical(cfg, bank):
    env = StarRisRsmaEnv(cfg, 0); out = []
    for i in range(len(bank)):
        env.reset(channel=bank.channel(i))
        m = env.evaluate_decoded_action(analytical_action(env))
        out.append(float(np.min(m["user_rates"])))
    return np.asarray(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--assets", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "results/physical_v6_full_r2/evidence/EVIDENCE_MANIFEST.json").read_text())
    assets = {k: a.assets / v["file"] for k, v in manifest["assets"].items()}
    banks = {}
    with zipfile.ZipFile(assets["scenario_banks"]) as z, tempfile.TemporaryDirectory() as tmp:
        for name in z.namelist():
            base = name.split("/")[-1]
            if base.endswith("_test.npz"):
                p = Path(tmp) / base; p.write_bytes(z.read(name)); banks[int(base[1:].split("_")[0])] = ScenarioBank.load(p)
    rows = []
    for n, bank in sorted(banks.items()):
        cfg = ExperimentConfig.from_yaml(ROOT / f"configs/v3/pilot_v6_soft_anchor_n{n}.yaml")
        mr = min_rates_analytical(cfg, bank)
        for t in THRESHOLDS:
            rows.append(dict(method="analytical_ris", n_ris=n, seed=-1, threshold=t, all_qos=float(np.mean(mr >= t)), min_rate_mean=float(mr.mean())))
        print(f"analytical N{n} min-rate mean {mr.mean():.4f}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        for method in METHODS:
            with zipfile.ZipFile(assets[f"{method}_training"]) as outer:
                for meta in sorted(manifest["training"][method]["archives"], key=lambda m: (int(m["n_ris"]), int(m["seed"]))):
                    n, seed = int(meta["n_ris"]), int(meta["seed"])
                    cfg = ExperimentConfig.from_yaml(ROOT / f"configs/v3/pilot_v6_soft_anchor_n{n}.yaml")
                    data = outer.read(member(outer, meta["file"]))
                    with zipfile.ZipFile(io.BytesIO(data)) as inner:
                        pt = Path(tmp) / "best.pt"; pt.write_bytes(inner.read(member(inner, "best.pt")))
                    env = StarRisRsmaEnv(cfg, seed)
                    agent, _ = load_checkpoint(pt, method, env.observation_dim, env.action_dim, cfg, "cpu")
                    mr = min_rates_policy(agent, method, cfg, banks[n], seed)
                    for t in THRESHOLDS:
                        rows.append(dict(method=method, n_ris=n, seed=seed, threshold=t, all_qos=float(np.mean(mr >= t)), min_rate_mean=float(mr.mean())))
                    print(f"{method} N{n} seed{seed} P(all>=0.5)={np.mean(mr>=0.5):.4f}", flush=True)
    df = pd.DataFrame(rows); df.to_csv(a.output / "TABLE_V6_QOS_THRESHOLD_PER_SEED.csv", index=False)
    summ = df.groupby(["method", "n_ris", "threshold"], as_index=False).agg(all_qos_mean=("all_qos", "mean"), seeds=("seed", "nunique"))
    summ.to_csv(a.output / "TABLE_V6_QOS_THRESHOLD_SENSITIVITY.csv", index=False)
    print(summ.pivot_table(index=["method", "n_ris"], columns="threshold", values="all_qos_mean").round(4).to_string())
    print("DONE")

if __name__ == "__main__":
    main()
