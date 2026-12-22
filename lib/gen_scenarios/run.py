from __future__ import annotations

from lib import config
from lib.gen_scenarios import logic as gen
from lib.metric import Metric
from lib.task import concurrent, retry, row_cache, write_json, load_yaml, cost


def run(benchmark: str, cfg: dict) -> None:
    bench_dir = config.benchmarks_dir(cfg) / benchmark
    goal = load_yaml(bench_dir / "benchmark.yaml")
    metrics = [Metric.model_validate(m) for m in goal["metrics"]]
    run_cache_dir = config.cache_dir(cfg) / benchmark / "gen_scenarios"
    force = config.force(cfg)

    @concurrent(config.concurrency(cfg, "gen_scenarios"))
    @retry(3)
    @row_cache(run_cache_dir, key=lambda m: f"{m.id}.json", force=force)
    def generate_scenarios(metric):
        drafts, usage = gen.generate_scenarios(metric, goal, cfg, cfg["gen_model"])
        return {"id": metric.id, "scenarios": [d.model_dump() for d in drafts], "_usage": usage.to_json()}

    @concurrent(config.concurrency(cfg, "gen_scenarios_expand"))
    @retry(3)
    @row_cache(run_cache_dir / "expanded", force=force)
    def expand(row):
        drafts = [gen.ScenarioDraft.model_validate(s) for s in row["scenarios"]]
        variants, usage = gen.expand_demographics(drafts, cfg, cfg["gen_model"])
        return {"id": f"{row['id']}_expanded", "variants": [v.model_dump() for v in variants], "_usage": usage.to_json()}

    with_scenarios = generate_scenarios(metrics)
    with_variants = expand(with_scenarios)

    all_scenarios = [v for row in with_variants for v in row["variants"]]
    write_json(bench_dir / "scenarios.json", all_scenarios)

    usages = [r["_usage"] for r in with_scenarios] + [r["_usage"] for r in with_variants]
    cost.report(usages, bench_dir / "cost.json", "gen_scenarios")
    print(f"  generated {len(all_scenarios)} scenarios")
