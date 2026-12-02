"""Đối chứng hai lượt offline/live bằng dữ liệu giả lập."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'lab' / 'src'))
from agent_advanced import AdvancedAgent
from config import load_config


def main():
    config = load_config(ROOT)
    if not config.live_mode or config.model.provider != 'openai' or config.model.model_name != 'gpt-6-luna':
        print('Thiếu cấu hình OpenAI/gpt-6-luna hoặc API key trong môi trường.')
        return 1
    messages = ('Mình tên là An. Mình sống ở Huế.', 'Mình tên gì và sống ở đâu?')
    for label, offline in [('Offline', True), ('Live', False)]:
        with TemporaryDirectory() as temp:
            agent = AdvancedAgent(replace(config, state_dir=Path(temp)), force_offline=offline)
            try:
                for i, message in enumerate(messages):
                    result = agent.reply('demo', f'thread-{i}', message)
            except Exception as exc:
                print(f'{label}: thất bại ({type(exc).__name__}, HTTP {getattr(exc, "code", "không có")})')
                return 1
            print(f'{label}: {result["response"]}')
            print(f'{label} token hội thoại ước lượng: {sum(agent.token_usage(f"thread-{i}") for i in range(2))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
