#!/usr/bin/env bash
# Usage: source dev_tools/with_llm_env.sh && python3 ... --mode live
# Reads the local key file into an environment variable. Never prints the token.
#
# 支持三类 OpenAI-compatible 提供方（key / endpoint 均只从环境变量读取）：
# 1. PyTRiO（默认，比赛唯一允许通道）: 仅设置 PYTRIO_API_KEY 即自动识别
#    端点 https://pytrio.com（/api/openai/v1/chat/completions），模型自动发现
# 2. （仅本地调试）任意 OpenAI-compatible API: RSI_LLM_PROVIDER=openai
#    key/端点由 OPENAI_API_KEY / OPENAI_BASE_URL 提供
# 比赛只允许 PyTRiO：默认通道即 PyTRiO，key 仅经环境变量传入
# （PYTRIO_API_KEY 或 RSI_LLM_API_KEY），不读任何本地 key 文件。
PROVIDER="${RSI_LLM_PROVIDER:-auto}"
if [ "$PROVIDER" = "auto" ]; then
  PROVIDER="pytrio"
fi
# pytrio / openai：不注入代理与模型默认值，端点由提供方决定，模型可自动发现。
export RSI_LLM_PROXY="${RSI_LLM_PROXY:-}"
export RSI_LLM_PROVIDER="${PROVIDER}"
