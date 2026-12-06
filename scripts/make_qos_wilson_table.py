"""Khoảng tin cậy Wilson 95% của xác suất tất cả UE đạt QoS, điều kiện theo từng chính sách/bộ giải.

Mỗi hàng = một chính sách cố định (method, N, seed) hoặc một bộ giải xác định (method, N), đánh giá trên
1.000 kịch bản kiểm thử coi là mẫu độc lập. Đây không phải khoảng tin cậy giữa các hạt giống.

python scripts/make_qos_wilson_table.py
"""
import csv, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/physical_v6_full_r2/tables/TABLE_V6_QOS_WILSON_PER_POLICY.csv"

def wilson(x: int, n: int, z: float = 1.959963984540054):
    p = x / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

def main() -> None:
    groups: dict[tuple, list[int]] = {}
    for r in csv.DictReader(open(ROOT / "results/physical_v6_full_r2/raw/DRL_V6_TEST_BEST_RAW_ALL.csv")):
        groups.setdefault((r["method"], int(r["n_ris"]), int(r["seed"])), []).append(int(str(r["all_qos"]).lower() in ("true", "1", "1.0")))
    for r in csv.DictReader(open(ROOT / "results/six_method_v2/raw/TRADITIONAL_TEST_RAW_ALL.csv")):
        groups.setdefault((r["method"], int(r["n_ris"]), -1), []).append(int(str(r["all_qos"]).lower() in ("true", "1", "1.0")))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "n_ris", "seed", "n_scenarios", "all_qos_successes", "all_qos_rate", "wilson95_low", "wilson95_high"])
        for (m, n, s), v in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
            lo, hi = wilson(sum(v), len(v)); w.writerow([m, n, s, len(v), sum(v), f"{sum(v)/len(v):.4f}", f"{lo:.5f}", f"{hi:.5f}"])
    print("wrote", OUT, len(groups), "rows")

if __name__ == "__main__":
    main()
