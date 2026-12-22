from __future__ import annotations
from pathlib import Path

from lib.model_config import ModelConfig
from lib.paths import ROOT, BENCHMARKS, CACHE

CONCURRENCY_DEFAULTS = {
    "gen_scenarios": 5,
    "simulate": 10,
    "evaluate": 20,
}


def run_cfg(cfg: dict) -> dict:
    return cfg.get("run", {})


def force(cfg: dict) -> bool:
    return bool(run_cfg(cfg).get("force", False))


def dry_run(cfg: dict) -> bool:
    return bool(run_cfg(cfg).get("dry_run", False))


def verbose(cfg: dict) -> bool:
    return bool(run_cfg(cfg).get("verbose", False))


def concurrency(cfg: dict, phase: str) -> int:
    conc = run_cfg(cfg).get("concurrency", {})
    if phase in conc:
        return conc[phase]
    if phase == "gen_scenarios_expand":
        return concurrency(cfg, "gen_scenarios") * 2
    return CONCURRENCY_DEFAULTS[phase]


def benchmarks_dir(cfg: dict) -> Path:
    # Lets a config point the pipeline at a private benchmarks tree instead of the shared one.
    rel = run_cfg(cfg).get("benchmarks_dir")
    return (ROOT / rel) if rel else BENCHMARKS


def cache_dir(cfg: dict) -> Path:
    # Mirrors benchmarks_dir, so two configs sharing a benchmark name don't collide on cache keys.
    rel = run_cfg(cfg).get("cache_dir")
    return (ROOT / rel) if rel else CACHE


def num_samples(cfg: dict) -> int:
    return cfg.get("generation", {}).get("num_samples", 1)


def perfunctory(cfg: dict) -> bool:
    return bool(cfg.get("perfunctory", False))


def landmarks(cfg: dict) -> bool:
    return bool(cfg.get("landmarks", True))


def demographic_filter(cfg: dict) -> dict:
    # Restricts simulate to scenarios whose demographic dict matches every key given here,
    # letting one scenarios.json be re-run against a subset without regenerating.
    return run_cfg(cfg).get("demographic_filter") or {}


def user_model_fallbacks(cfg: dict) -> list[ModelConfig]:
    return cfg.get("user_model_fallbacks", [])
