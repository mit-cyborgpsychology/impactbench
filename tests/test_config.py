import asyncio

import pytest
import yaml
from pydantic import ValidationError

from lib.config import Benchmark, Config, Options
from main import main, run_benchmark


def test_defaults():
    assert Options().model_parallelism == 1
    assert not Options().dry_run


@pytest.mark.parametrize("labels", [[], ["??? "], ["a", "A!"]])
def test_bad_labels(benchmark, labels):
    data = yaml.safe_load((benchmark / "benchmark.yaml").read_bytes())
    with pytest.raises(ValidationError):
        Benchmark.model_validate({**data, "demographics": labels})


def test_custom_directory_dry_run(benchmark, config, tmp_path, capsys):
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    asyncio.run(main(["all", "--config", str(path), "--dry-run"]))
    assert "example: all, 1 metrics, 2 scenarios" in capsys.readouterr().out
    assert not (benchmark / "templates").exists()
    assert not config.run.output_dir.exists()


def test_invalid_target(benchmark, config):
    with pytest.raises(ValueError, match="Unknown simulate model"):
        asyncio.run(run_benchmark(benchmark, config, model="other"))


def test_invalid_concurrency():
    with pytest.raises(ValidationError):
        Options(model_parallelism=0)


def test_duplicate_targets(config):
    data = config.model_dump()
    data["simulate"]["targets"] *= 2
    with pytest.raises(ValidationError, match="Duplicate"):
        Config.model_validate(data)
