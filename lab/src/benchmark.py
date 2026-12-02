from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import unicodedata

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding='utf-8'))


def recall_points(answer: str, expected: list[str]) -> float:
    normalize = lambda text: unicodedata.normalize('NFC', text).casefold()
    if not expected:
        return 0.0
    hits = sum(normalize(item) in normalize(answer) for item in expected)
    return 1.0 if hits == len(expected) else 0.5 if hits else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    return 5.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    users = {conversation['user_id'] for conversation in conversations}
    before = sum(agent.memory_file_size(user) for user in users)
    threads = []
    recalls, qualities = [], []
    for index, conversation in enumerate(conversations):
        user = conversation['user_id']
        thread = f'train-{index}'
        threads.append(thread)
        for turn in conversation['turns']:
            agent.reply(user, thread, turn)
        for question_index, question in enumerate(conversation['recall_questions']):
            thread = f'recall-{index}-{question_index}'
            threads.append(thread)
            answer = agent.reply(user, thread, question['question'])['response']
            expected = question['expected_contains']
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))
    return BenchmarkRow(agent_name, sum(agent.token_usage(t) for t in threads),
                        sum(agent.prompt_token_usage(t) for t in threads),
                        sum(recalls) / len(recalls) if recalls else 0.0,
                        sum(qualities) / len(qualities) if qualities else 0.0,
                        sum(agent.memory_file_size(u) for u in users) - before,
                        sum(agent.compaction_count(t) for t in threads))


def format_rows(rows: list[BenchmarkRow]) -> str:
    from tabulate import tabulate
    return tabulate([[r.agent_name, r.agent_tokens_only, r.prompt_tokens_processed,
                      f'{r.recall_score:.2f}', f'{r.response_quality:.2f}',
                      r.memory_growth_bytes, r.compactions] for r in rows],
                    headers=['Agent', 'Agent tokens only', 'Prompt tokens processed', 'Cross-session recall',
                             'Response quality', 'Memory growth (bytes)', 'Compactions'], tablefmt='github')


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    for title, filename in [('Standard benchmark', 'conversations.json'),
                            ('Long-context stress benchmark', 'advanced_long_context.json')]:
        conversations = load_conversations(config.data_dir / filename)
        with TemporaryDirectory() as temp:
            suite_config = replace(config, state_dir=Path(temp))
            rows = [run_agent_benchmark(name, cls(suite_config, force_offline=True), conversations, suite_config)
                    for name, cls in [('Baseline', BaselineAgent), ('Advanced', AdvancedAgent)]]
            print(title)
            print(format_rows(rows))
            print()


if __name__ == '__main__':
    main()
