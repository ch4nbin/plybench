from dataclasses import asdict, dataclass
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .policy import Observation


SYSTEM_PROMPT = (
    'Allocate the remaining chess inspections to maximize puzzles solved. '
    'Choose one eligible puzzle ID and return a JSON object with exactly one key, "puzzle_id". '
    'An inspection checks the first untested move in that puzzle. '
    'The final answer uses a verified mate if found, otherwise the first untested move.'
)


@dataclass(frozen=True)
class ModelPolicy:
    model: str
    endpoint: str

    @property
    def name(self) -> str:
        return f"model:{self.model}"

    def choose_puzzle(self, observation: Observation) -> str:
        request = Request(
            self.endpoint,
            data=json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(asdict(observation))},
                ],
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                payload = json.load(response)
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Model endpoint request failed for {self.model}: {error}") from error
        except (ValueError, UnicodeError) as error:
            raise ValueError(f"Model endpoint returned invalid JSON for {self.model}") from error

        try:
            action = json.loads(payload["choices"][0]["message"]["content"])
            puzzle_id = action["puzzle_id"]
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ValueError(f"Model {self.model} did not return a puzzle_id action") from error
        if set(action) != {"puzzle_id"} or not isinstance(puzzle_id, str):
            raise ValueError(f"Model {self.model} must return exactly one string puzzle_id")
        return puzzle_id
