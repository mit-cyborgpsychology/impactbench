from __future__ import annotations

from lib import config
from lib.gen_metrics import logic as gen
from lib.task import load_yaml, save_yaml, cost


def run(benchmark: str, cfg: dict) -> None:
    bench_dir = config.benchmarks_dir(cfg) / benchmark
    goal = load_yaml(bench_dir / "benchmark.yaml")

    metrics, usage = gen.generate_metrics(
        name=goal["name"],
        description=goal["description"],
        user_cfg=cfg["gen_model"],
    )

    goal["metrics"] = [m.model_dump() for m in metrics]
    save_yaml(bench_dir / "benchmark.yaml", goal)

    cost.report([usage.to_json()], bench_dir / "cost.json", "gen_metrics")
    print(f"  generated {len(metrics)} metrics")
