# Local AI Discord Bot

This package connects a Discord bot to local chat and support services.

## Local configuration

Set `DISCORD_CHANNEL_GENERAL_ID` and/or `DISCORD_CHANNEL_SUPPORT_ID` to the Discord channel IDs where the bot may respond. Optional labels and service URLs use `DISCORD_CHANNEL_GENERAL_LABEL`, `DISCORD_CHANNEL_SUPPORT_LABEL`, `LOCAL_AI_CHAT_URL`, and `LOCAL_AI_SUPPORT_URL`.

Create a local, untracked `discord_config.json` next to `discord_local_ai.py` with the bot token:

```json
{"bot_token": "YOUR_DISCORD_BOT_TOKEN"}
```

Keep this file private. The local channel settings file and conversation histories are intentionally not included in this package.

Install dependencies with `install_windows.bat`, then start with `start_windows.bat`. The WebUI services and Ollama must be running on the configured host.
