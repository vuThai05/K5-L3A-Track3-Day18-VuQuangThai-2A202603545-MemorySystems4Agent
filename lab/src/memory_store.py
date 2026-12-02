from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from vi_text import normalize_text, split_sentences

PROFILE_FIELDS = {
    "name": "Tên", "location": "Nơi ở hiện tại", "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn", "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích", "favorite_food": "Món ăn yêu thích", "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    text = text.strip()
    return (len(text) + 3) // 4 if text else 0


@dataclass
class UserProfileStore:
    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not user_id or user_id in {".", ".."} or chr(92) in user_id or re.search(r'[\/:*?"<>|\x00-\x1f]', user_id):
            raise ValueError("Unsafe user ID")
        root = Path(self.root_dir).resolve()
        result = (root / user_id / "User.md").resolve()
        if not result.is_relative_to(root):
            raise ValueError("Unsafe user ID")
        return result

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """Trích các câu khẳng định ổn định bằng quy tắc; không coi câu hỏi là fact."""
    result: dict[str, str] = {}
    for sentence in split_sentences(normalize_text(message)):
        if '?' in sentence or re.search(r'\b(?:là gì|tên gì|nghề gì|con gì|ở đâu)\b', sentence, re.I):
            continue
        text = sentence.strip(' .!')
        lower = text.casefold()
        patterns = {
            "name": r'(?:mình|tôi|tên mình)\s+tên\s+(?:là\s+)?([^,.!?]+)|tên mình\s+(?:là\s+)?([^,.!?]+)',
            "favorite_drink": r'(?:đồ uống yêu thích\s*(?:của mình)?\s*(?:là|:)\s*)([^,.!?]+)',
            "favorite_food": r'(?:món ăn yêu thích\s*(?:của mình)?\s*(?:là|:)\s*)([^,.!?]+)',
            "pet": r'(?:mình|tôi)\s+nuôi\s+([^,.!?]+)',
        }
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.I)
            if match:
                result[key] = next(g.strip() for g in match.groups() if g)
        # Xét từng mệnh đề để thông tin phủ định không che mất đính chính sau dấu phẩy/chấm phẩy.
        for clause in re.split(r'[,;]|\bchứ\s+không\s+còn\b', text, flags=re.I):
            clause_lower = clause.casefold()
            if any(word in clause_lower for word in ('không sống', 'không còn', 'trước đây', 'từng ở', 'chỉ là nơi', 'ví dụ cũ', 'đừng lấy')):
                continue
            match = re.search(r'(?:chuyển sang sống ở|đang sống ở|sống ở|sống tại|đang ở|hiện ở|mình ở|tôi ở|nơi ở hiện tại là)\s+(.+)', clause, re.I)
            if match:
                value = re.split(r'\s+(?:chứ|và|nhưng|trong|để|dù|nữa)\b', match.group(1), flags=re.I)[0].strip()
                if value:
                    result['location'] = value
            if 'câu đùa' not in lower and not re.search(r'\b(?:từng|trước đây|không còn)\b', clause_lower):
                match = re.search(r'(?:chuyển sang|nghề(?: nghiệp)?(?: hiện tại)? (?:vẫn )?là|(?:mình|tôi) (?:vẫn )?(?:đang )?làm|(?:hiện|giờ) (?:mình|tôi) là)\s+(.+)', clause, re.I)
                if match:
                    value = re.split(r'\s+(?:cho|và|chứ|nhưng|nữa|từ)\b', match.group(1), flags=re.I)[0].strip()
                    if value and not value.casefold().startswith(('việc', 'sạch', 'ở ', 'sống ở')):
                        result['profession'] = value
        if ('trả lời' in lower or 'style' in lower or 'giải thích' in lower) and any(w in lower for w in ('ngắn gọn', '3 bullet', 'bullet ngắn')):
            match = re.search(r'(?:style trả lời|trả lời|giải thích).*', text, re.I)
            result['response_style'] = match.group(0) if match else text
        interest = re.search(r'(?:mình|tôi)\s+(?:đang quan tâm(?: nhiều đến)?|thích)\s+(.+)', text, re.I)
        if interest and not any(w in interest.group(1).casefold() for w in ('cách giải thích', 'câu trả lời', 'kiểu khái quát')):
            value = re.split(r'[,;]\s*(?:trước đây|từng|hiện (?:mình|tôi)|mình không còn|tôi không còn)\b', interest.group(1), flags=re.I)[0]
            result['interests'] = value.strip()
    return result


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    facts: dict[str, str] = {}
    snippets = []
    for message in messages:
        if message.get('role') == 'user':
            content = message.get('content', '')
            facts.update(extract_profile_updates(content))
            if not facts and content.strip():
                snippets.append(normalize_text(content)[:100])
    items = [f'{PROFILE_FIELDS.get(k, k)}: {v}' for k, v in facts.items()]
    return '\n'.join((items + snippets[:max_items])[:max_items])


@dataclass
class CompactMemoryManager:
    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        state = self.state.setdefault(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        messages = state['messages']
        messages.append({'role': role, 'content': content})
        size = estimate_tokens(state['summary']) + sum(estimate_tokens(m['content']) for m in messages)
        keep = max(0, self.keep_messages)
        labels = {label: key for key, label in PROFILE_FIELDS.items()}
        facts, notes = {}, []
        for line in state['summary'].splitlines():
            label, separator, value = line.partition(': ')
            if separator and label in labels:
                facts[labels[label]] = value
            else:
                notes.append(line)

        def apply_updates(updates):
            nonlocal notes
            for key, value in updates.items():
                old = facts.get(key)
                if old and old.casefold() != value.casefold():
                    notes = [note for note in notes if old.casefold() not in note.casefold()]
                facts[key] = value

        if size > self.threshold_tokens and len(messages) > keep:
            cut = len(messages) - keep
            old_messages = messages[:cut]
            del messages[:cut]
            for item in old_messages:
                if item['role'] != 'user':
                    continue
                updates = extract_profile_updates(item['content'])
                if updates:
                    apply_updates(updates)
                else:
                    note = normalize_text(item['content'])[:100]
                    if note and note not in notes:
                        notes.append(note)
            state['compactions'] += 1

        # Nếu fact đã nằm trong summary, đính chính còn ở recent vẫn phải thay fact cũ.
        for item in messages:
            if item['role'] == 'user':
                updates = extract_profile_updates(item['content'])
                apply_updates({key: value for key, value in updates.items() if key in facts})
        state['summary'] = '\n'.join(
            [f'{PROFILE_FIELDS[key]}: {value}' for key, value in facts.items()] + notes[:6]
        )

    def context(self, thread_id: str) -> dict[str, object]:
        state = self.state.get(thread_id, {'messages': [], 'summary': '', 'compactions': 0})
        return {'messages': [dict(m) for m in state['messages']], 'summary': state['summary'], 'compactions': state['compactions']}

    def compaction_count(self, thread_id: str) -> int:
        return int(self.context(thread_id)['compactions'])
