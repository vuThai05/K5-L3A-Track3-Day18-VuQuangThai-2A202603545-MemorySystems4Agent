from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    return replace(load_config(tmp_path), state_dir=tmp_path / "state", compact_threshold_tokens=80, compact_keep_messages=2)


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    store.write_text("an", "Huế; Huế")
    store.write_text("binh", "Hà Nội")
    assert store.edit_text("an", "Huế", "Đà Nẵng")
    assert store.read_text("an") == "Đà Nẵng; Huế"
    assert store.read_text("binh") == "Hà Nội"
    assert not store.edit_text("an", "không có", "x")


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("one", "user", "Mình tên là Ngọc An.")
    for index in range(12):
        manager.append("one", "user", f"Bối cảnh kỹ thuật dài {index}. " * 20)
    manager.append("one", "user", "Tin cuối")
    context = manager.context("one")
    assert context["compactions"] > 0
    assert "Ngọc An" in context["summary"]
    assert context["messages"][-1]["content"] == "Tin cuối"
    assert manager.compaction_count("another") == 0


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("an", "old", "Mình tên là Lan Anh.")
    baseline_answer = baseline.reply("an", "new", "Mình tên gì?")["response"]
    advanced_answer = AdvancedAgent(config, force_offline=True).reply("an", "new", "Mình tên gì?")["response"]
    assert "lan anh" not in baseline_answer.casefold()
    assert "lan anh" in advanced_answer.casefold()


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(30):
        message = ("Bối cảnh hệ thống phần mềm dài. " * 15) + str(index)
        baseline.reply("an", "long", message)
        advanced.reply("an", "long", message)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")


def test_correction_does_not_repeat_old_location_from_style(tmp_path: Path) -> None:
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('an', 'old', 'Mình đang ở Huế và muốn bạn trả lời ngắn gọn.')
    agent.reply('an', 'old', 'Mình không còn ở Huế, giờ mình chuyển sang sống ở Đà Nẵng.')
    answer = agent.reply('an', 'new', 'Hiện tại mình sống ở đâu?')['response'].casefold()
    assert 'đà nẵng' in answer
    assert 'huế' not in answer


def test_baseline_does_not_share_same_thread_between_users(tmp_path: Path) -> None:
    agent = BaselineAgent(make_config(tmp_path), force_offline=True)
    agent.reply('an', 'shared', 'Mình tên là Lan Anh.')
    answer = agent.reply('binh', 'shared', 'Mình tên gì?')['response'].casefold()
    assert 'lan anh' not in answer


def test_confidence_threshold_controls_persistence(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    strict = AdvancedAgent(replace(config, state_dir=tmp_path / 'strict', confidence_threshold=0.7), force_offline=True)
    permissive = AdvancedAgent(replace(config, state_dir=tmp_path / 'permissive', confidence_threshold=0.4), force_offline=True)
    for agent in (strict, permissive):
        agent.reply('an', 'one', 'Mình có lẽ đang sống ở Huế.')
    assert 'huế' not in strict.profile_store.read_text('an').casefold()
    assert 'huế' in permissive.profile_store.read_text('an').casefold()
    strict.reply('an', 'one', 'Mình đang sống ở Đà Nẵng.')
    assert 'đà nẵng' in strict.profile_store.read_text('an').casefold()


def test_live_model_uses_profile_and_records_response(tmp_path: Path, monkeypatch) -> None:
    import json
    import agent_baseline
    from dataclasses import replace

    class FakeResponse:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def read(self):
            return json.dumps({'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'Xin chào Lan Anh'}]}]}).encode()

    calls = []
    def fake_urlopen(request, timeout):
        calls.append(json.loads(request.data))
        return FakeResponse()

    monkeypatch.setattr(agent_baseline, 'urlopen', fake_urlopen, raising=False)
    config = make_config(tmp_path)
    config = replace(config, live_mode=True, model=replace(config.model, provider='openai', model_name='gpt-6-luna', api_key='test-key'))
    agent = AdvancedAgent(config)
    answer = agent.reply('an', 'one', 'Mình tên là Lan Anh.')['response']
    assert answer == 'Xin chào Lan Anh'
    assert calls[0]['model'] == 'gpt-6-luna'
    assert 'Lan Anh' in str(calls[0]['input'])
    assert agent.token_usage('one') > 0


def test_decay_expires_only_after_twenty_unmentioned_turns(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv('MEMORY_DECAY_ENABLED', '1')
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply('an', 'one', 'Mình đang sống ở Huế.')
    for _ in range(19):
        agent.reply('an', 'one', 'Xin chào.')
    assert 'Huế' in agent.profile_store.read_text('an')
    agent.reply('an', 'one', 'Nhắc đến Huế.')
    agent = AdvancedAgent(config, force_offline=True)
    for _ in range(19):
        agent.reply('an', 'one', 'Xin chào.')
    assert 'Huế' in agent.profile_store.read_text('an')
    agent.reply('an', 'one', 'Xin chào.')
    assert 'Huế' not in agent.profile_store.read_text('an')


def test_decay_is_disabled_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv('MEMORY_DECAY_ENABLED', raising=False)
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('an', 'one', 'Mình đang sống ở Huế.')
    for _ in range(25):
        agent.reply('an', 'one', 'Xin chào.')
    assert 'Huế' in agent.profile_store.read_text('an')


def test_compact_updates_old_fact_when_correction_is_recent():
    manager = CompactMemoryManager(threshold_tokens=60, keep_messages=2)
    manager.append('thread', 'user', 'Mình đang sống ở Huế.')
    for _ in range(5):
        manager.append('thread', 'user', 'Bối cảnh dài về hệ thống. ' * 25)
    assert 'Huế' in manager.context('thread')['summary']
    manager.append('thread', 'user', 'Mình không còn ở Huế, giờ mình chuyển sang sống ở Đà Lạt.')
    summary = manager.context('thread')['summary']
    assert 'Đà Lạt' in summary and 'Huế' not in summary
    for _ in range(5):
        manager.append('thread', 'user', 'Một đoạn bối cảnh khác. ' * 25)
    summary = manager.context('thread')['summary']
    assert 'Đà Lạt' in summary and 'Huế' not in summary


def test_corrections_and_noise_in_unseen_wording(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('an', 'shared', 'Tôi tên là Minh Châu. Tôi đang sống ở Huế. Tôi làm kỹ sư dữ liệu.')
    agent.reply('an', 'shared', 'Tôi thích Python, trước đây mình ở Huế.')
    agent.reply('an', 'shared', 'Tôi không sống ở Hà Nội; hiện tôi sống tại Đà Lạt.')
    agent.reply('an', 'shared', 'Tôi từng là kỹ sư dữ liệu, hiện tôi là bác sĩ.')
    agent.reply('binh', 'shared', 'Tôi tên là Mai. Tôi đang sống ở Vinh.')
    answer = agent.reply('an', 'fresh', 'Tôi tên gì, ở đâu và làm nghề gì?')['response'].casefold()
    assert all(value in answer for value in ('minh châu', 'đà lạt', 'bác sĩ'))
    assert all(value not in answer for value in ('huế', 'hà nội', 'kỹ sư dữ liệu', 'vinh'))


def test_recall_requests_do_not_change_stored_facts(tmp_path: Path):
    agent = AdvancedAgent(make_config(tmp_path), force_offline=True)
    agent.reply('an', 'learn', 'Mình thích nước cam. Đồ uống yêu thích là nước cam.')
    agent.reply('an', 'learn', 'Mình đang ở Huế.')
    agent.reply('an', 'learn', 'Giờ mình đang ở Đà Lạt chứ không còn ở Huế nữa.')
    before = agent.profile_store.read_text('an')
    agent.reply('an', 'recall', 'Nhắc lại giúp mình nơi ở và đồ uống yêu thích là gì.')
    assert agent.profile_store.read_text('an') == before
    assert 'Đà Lạt' in before and 'nước cam' in before
    assert 'Huế' not in before
