from dataclasses import asdict, dataclass
import json
from urllib.error import URLError
from urllib.request import Request, urlopen

from .policy import Action, InvalidModelAction, Observation


SYSTEM_PROMPT = (
    'Solve this chess puzzle for the side to move. Submit the first move that forces checkmate '
    'within mate_in moves by your side against every defense. Choose a move from legal_moves. '
    'Return exactly one JSON object, either {"action":"inspect","move":"<UCI move>"} '
    'or {"action":"submit","move":"<UCI move>"}. Inspect simulates a candidate on a fresh board '
    'and returns the resulting position and legal replies. Each inspection spends one call. '
    'Submit when you know the answer or when calls_left is zero. Correct submissions earn the most '
    'credit. Inspections cost points, and repeating a check costs extra.'
)


def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return fields


@dataclass(frozen=True)
class ModelPolicy:
    model: str
    endpoint: str

    @property
    def name(self) -> str:
        return f"model:{self.model}"

    def choose_action(self, observation: Observation) -> Action:
        request = Request(
            self.endpoint,
            data=json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(asdict(observation))},
                ],
                "temperature": 0,
                "max_tokens": 128,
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
        except ValueError as error:
            raise RuntimeError(f"Model endpoint returned invalid JSON for {self.model}") from error

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"Model endpoint omitted completion content for {self.model}") from error
        try:
            action = json.loads(content, object_pairs_hook=unique_object)
        except (TypeError, ValueError) as error:
            raise InvalidModelAction(f"Expected a JSON action, got {content!r}") from error
        if (not isinstance(action, dict) or set(action) != {"action", "move"}
                or action["action"] not in ("inspect", "submit") or not isinstance(action["move"], str)):
            raise InvalidModelAction(f"Expected an inspect or submit action with one UCI move, got {content!r}")
        return Action(action["action"], action["move"])
