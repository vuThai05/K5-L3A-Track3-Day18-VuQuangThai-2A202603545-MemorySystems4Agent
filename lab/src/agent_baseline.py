from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import json
from urllib.request import Request, urlopen

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates


def invoke_live(config, messages: list[dict[str, str]]) -> str:
    if config.model.provider != 'openai' or not config.model.api_key:
        raise ValueError('Live mode requires an OpenAI API key and provider openai.')
    payload = json.dumps({'model': config.model.model_name, 'input': messages}, ensure_ascii=False).encode('utf-8')
    request = Request('https://api.openai.com/v1/responses', data=payload,
                      headers={'Authorization': 'Bearer ' + config.model.api_key, 'Content-Type': 'application/json'}, method='POST')
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    parts = [part.get('text', '') for item in result.get('output', []) if item.get('type') == 'message'
             for part in item.get('content', []) if part.get('type') == 'output_text']
    if not parts:
        raise ValueError('Live response did not contain output text.')
    return ''.join(parts)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None
        self._thread_keys: dict[str, set[str]] = {}

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = repr((user_id, thread_id))
        self._thread_keys.setdefault(thread_id, set()).add(key)
        return self._reply_offline(key, message)

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].token_usage for key in self._thread_keys.get(thread_id, ()))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[key].prompt_tokens_processed for key in self._thread_keys.get(thread_id, ()))

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def memory_file_size(self, user_id: str) -> int:
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        state = self.sessions.setdefault(thread_id, SessionState())
        state.messages.append({'role': 'user', 'content': message})
        state.prompt_tokens_processed += sum(estimate_tokens(m['content']) for m in state.messages)
        facts = {}
        for item in state.messages:
            if item['role'] == 'user':
                facts.update(extract_profile_updates(item['content']))
        if self.config.live_mode and not self.force_offline:
            response = invoke_live(self.config, state.messages)
        else:
            response = '; '.join(facts.values()) if ('?' in message and facts) else 'Đã ghi nhận.'
        state.messages.append({'role': 'assistant', 'content': response})
        state.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {'response': response}

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError('Live mode is an optional extension.')
