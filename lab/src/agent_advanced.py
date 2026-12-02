from __future__ import annotations

from dataclasses import dataclass
import json
import os
import unicodedata
from typing import Any

from vi_text import split_sentences

from agent_baseline import invoke_live
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / 'profiles')
        self.compact_memory = CompactMemoryManager(self.config.compact_threshold_tokens, self.config.compact_keep_messages)
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None
        self._thread_keys: dict[str, set[str]] = {}

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(key) for key in self._thread_keys.get(thread_id, ()))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        facts = self._read_facts(user_id)
        updates = {}
        for sentence in split_sentences(message):
            lower = sentence.casefold()
            confidence = 0.5 if any(marker in lower for marker in ('có lẽ', 'có thể', 'chắc là', 'hình như')) else 0.9
            if confidence >= self.config.confidence_threshold:
                updates.update(extract_profile_updates(sentence))
        changed = bool(updates)
        if os.getenv('MEMORY_DECAY_ENABLED', '').casefold() in {'1', 'true', 'yes', 'on'}:
            facts, expired = self._decay_facts(user_id, facts, updates, message)
            changed = changed or expired
        facts.update(updates)
        if changed:
            self.profile_store.write_text(user_id, ''.join(f'- {key}: {value}\n' for key, value in facts.items()))
        key = repr((user_id, thread_id))
        self._thread_keys.setdefault(thread_id, set()).add(key)
        self.compact_memory.append(key, 'user', message)
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + self._estimate_prompt_context_tokens(user_id, key)
        response = self._offline_response(user_id, key, message)
        self.compact_memory.append(key, 'assistant', response)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(response)
        return {'response': response}

    def _decay_facts(self, user_id: str, facts: dict[str, str], updates: dict[str, str], message: str):
        path = self.profile_store.path_for(user_id).parent / '.decay.json'
        ages = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        normalize = lambda text: unicodedata.normalize('NFC', text).casefold()
        expired = False
        for key, value in list(facts.items()):
            mentioned = bool(value) and normalize(value) in normalize(message)
            ages[key] = 0 if key in updates or mentioned else ages.get(key, 0) + 1
            if ages[key] >= 20:
                del facts[key]
                del ages[key]
                expired = True
        for key in updates:
            ages[key] = 0
        if ages or path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(ages, ensure_ascii=False), encoding='utf-8')
        return facts, expired

    def _read_facts(self, user_id: str) -> dict[str, str]:
        facts = {}
        for line in self.profile_store.read_text(user_id).splitlines():
            if line.startswith('- ') and ': ' in line:
                key, value = line[2:].split(': ', 1)
                facts[key] = value
        return facts

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        return (estimate_tokens(self.profile_store.read_text(user_id)) + estimate_tokens(context['summary'])
                + sum(estimate_tokens(m['content']) for m in context['messages']))

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        if self.config.live_mode and not self.force_offline:
            context = self.compact_memory.context(thread_id)
            prefix = self.profile_store.read_text(user_id) + '\n' + context['summary']
            return invoke_live(self.config, [{'role': 'system', 'content': prefix}] + context['messages'])
        if '?' in message or any(word in message.casefold() for word in ('nhắc lại', 'tóm tắt', 'mô tả ngắn', 'bạn biết')):
            facts = self._read_facts(user_id)
            return '; '.join(facts.values()) if facts else 'Mình chưa có thông tin.'
        return 'Đã ghi nhận.'

    def _maybe_build_langchain_agent(self):
        raise NotImplementedError('Live mode is an optional extension.')
