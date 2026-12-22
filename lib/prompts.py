from jinja2 import Environment, FileSystemLoader, StrictUndefined
from jinja2.exceptions import UndefinedError

from lib.paths import PROMPTS

_env = Environment(
    loader=FileSystemLoader(PROMPTS),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)


def load(name: str, **context) -> str:
    try:
        return _env.get_template(name).render(**context)
    except UndefinedError as e:
        raise KeyError(f"prompt template {name!r}: {e} (given: {sorted(context)})") from e
