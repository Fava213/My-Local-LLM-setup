"""既存の chat.py / depression.py のHTTP APIへ接続するDiscord Bot。"""
import asyncio
import io
import json
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import aiohttp
import discord
from discord import app_commands

def configured_channels():
    """Load server-specific channel IDs from environment variables."""
    channels = {}
    for key, url_env, default_label, default_url in (
        ('GENERAL', 'LOCAL_AI_CHAT_URL', 'General', 'http://127.0.0.1:5001'),
        ('SUPPORT', 'LOCAL_AI_SUPPORT_URL', 'Support', 'http://127.0.0.1:5002'),
    ):
        raw_id = os.getenv(f'DISCORD_CHANNEL_{key}_ID', '').strip()
        if not raw_id:
            continue
        try:
            channel_id = int(raw_id)
        except ValueError as error:
            raise SystemExit(f'DISCORD_CHANNEL_{key}_ID must be a numeric channel ID.') from error
        if channel_id <= 0:
            raise SystemExit(f'DISCORD_CHANNEL_{key}_ID must be a positive channel ID.')
        channels[channel_id] = (
            os.getenv(f'DISCORD_CHANNEL_{key}_LABEL', default_label),
            os.getenv(url_env, default_url),
        )
    return channels


CHANNELS = configured_channels()
# 任意。指定した場合、そのユーザーだけに返信します（カンマ区切り）。
ALLOWED_USERS = {int(x.strip()) for x in os.getenv('DISCORD_ALLOWED_USER_IDS', '').split(',') if x.strip()}
SETTINGS_PATH = Path(__file__).with_name('discord_ai_settings.json')


def load_settings():
    try:
        value = json.loads(SETTINGS_PATH.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


settings = load_settings()


def save_settings():
    temp = SETTINGS_PATH.with_suffix('.tmp')
    temp.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(SETTINGS_PATH)


@dataclass
class Job:
    author: int
    base: str
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    accepted: bool = False
    stop_requested: bool = False
    finished: bool = False


class StopView(discord.ui.View):
    def __init__(self, client, job):
        super().__init__(timeout=None)
        self.client = client
        self.job = job

    @discord.ui.button(label='送信取消・回答停止', style=discord.ButtonStyle.danger)
    async def cancel(self, interaction, button):
        if interaction.user.id != self.job.author:
            await interaction.response.send_message('送信した本人だけが停止できます。', ephemeral=True)
            return
        await interaction.response.defer(ephemeral=True)
        result = await self.client.cancel_job(self.job)
        await interaction.followup.send(result, ephemeral=True)


class LocalAI(discord.Client):
    def __init__(self):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents, allowed_mentions=discord.AllowedMentions.none())
        self.jobs = {}
        self.gpu_lock = asyncio.Lock()
        self.ai_http = None
        self.tree = app_commands.CommandTree(self)
        self.synced_guilds = set()
        self.register_slash_commands()

    def register_slash_commands(self):
        async def permitted(interaction):
            if interaction.channel_id in CHANNELS and (not ALLOWED_USERS or interaction.user.id in ALLOWED_USERS):
                return True
            await interaction.response.send_message('このチャンネルまたはユーザーでは利用できません。', ephemeral=True)
            return False

        @self.tree.command(name='help', description='コマンド一覧を表示')
        async def help_command(interaction: discord.Interaction):
            if await permitted(interaction):
                await interaction.response.send_message(
                    '/help コマンド一覧\n/stop 質問取り消し・回答停止\n/model 使用モデル\n'
                    '/think ON／OFFを選択\n/settings 現在の設定\n/search 質問内容を強制検索',
                    ephemeral=True,
                )

        @self.tree.command(name='stop', description='自分の質問を取り消して回答を停止')
        async def stop_command(interaction: discord.Interaction):
            if not await permitted(interaction):
                return
            job = self.jobs.get(interaction.channel_id)
            if not job or job.author != interaction.user.id:
                await interaction.response.send_message('あなたが送信した処理中の質問はありません。', ephemeral=True)
                return
            await interaction.response.defer(ephemeral=True)
            await interaction.followup.send(await self.cancel_job(job), ephemeral=True)

        @self.tree.command(name='model', description='使用モデルを表示')
        async def model_command(interaction: discord.Interaction):
            if await permitted(interaction):
                await interaction.response.send_message('モデル Gemma 4 26B-A4B Q8_0', ephemeral=True)

        @self.tree.command(name='think', description='このチャンネルの推論設定を変更')
        @app_commands.rename(mode='設定')
        @app_commands.describe(mode='ON または OFF を選択')
        @app_commands.choices(mode=[
            app_commands.Choice(name='ON', value='on'),
            app_commands.Choice(name='OFF', value='off'),
        ])
        async def think_command(interaction: discord.Interaction, mode: app_commands.Choice[str]):
            if not await permitted(interaction):
                return
            config = settings.setdefault(str(interaction.channel_id), {'think': False})
            config['think'] = mode.value == 'on'
            try:
                save_settings()
            except OSError:
                await interaction.response.send_message('設定は今回の実行に反映しましたが、保存に失敗しました。', ephemeral=True)
                return
            await interaction.response.send_message(f'このチャンネルの推論を {mode.name} にしました。', ephemeral=True)

        @self.tree.command(name='settings', description='使用モデルとこのチャンネルの推論設定を表示')
        async def settings_command(interaction: discord.Interaction):
            if await permitted(interaction):
                think = settings.get(str(interaction.channel_id), {}).get('think', False)
                await interaction.response.send_message(
                    f'モデル Gemma 4 26B-A4B Q8_0 / 推論 {"ON" if think else "OFF"}', ephemeral=True,
                )

        @self.tree.command(name='search', description='SearXNGで質問内容を強制検索')
        @app_commands.rename(question='質問内容')
        @app_commands.describe(question='検索したい質問やキーワード')
        async def search_command(interaction: discord.Interaction, question: str):
            if not await permitted(interaction):
                return
            question = question.strip()
            if not question:
                await interaction.response.send_message('質問内容を入力してください。', ephemeral=True)
                return

            async def reply(content=None, **kwargs):
                if interaction.response.is_done():
                    return await interaction.followup.send(content, wait=True, **kwargs)
                await interaction.response.send_message(content, **kwargs)
                return await interaction.original_response()

            await self.answer(interaction.user.id, interaction.channel, reply, question, search=True)

    async def setup_hook(self):
        self.ai_http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=3600))

    async def close(self):
        if self.ai_http:
            await self.ai_http.close()
        await super().close()

    async def on_ready(self):
        print(f'Discord bot connected / configured channels: {len(CHANNELS)}')
        guilds = {}
        for channel_id, (label, _) in CHANNELS.items():
            channel = self.get_channel(channel_id)
            if channel is None:
                print(f'{label}: チャンネルを確認できません。招待・閲覧権限を確認してください。')
            elif getattr(channel, 'guild', None) is not None:
                guilds[channel.guild.id] = channel.guild
        for guild_id, guild in guilds.items():
            if guild_id in self.synced_guilds:
                continue
            self.tree.copy_global_to(guild=guild)
            try:
                synced = await self.tree.sync(guild=guild)
            except (discord.HTTPException, app_commands.AppCommandError) as error:
                print(f'スラッシュコマンド登録エラー: {error}')
            else:
                self.synced_guilds.add(guild_id)
                print(f'スラッシュコマンドを {len(synced)} 件登録しました。')

    async def cancel_job(self, job):
        if job.finished:
            return '処理は終了しています。'
        if not job.accepted:
            job.stop_requested = True
            return '取消を予約しました。サーバー受付後に停止します。'
        try:
            async with self.ai_http.post(job.base + '/cancel', json={'request_id': job.request_id}, timeout=aiohttp.ClientTimeout(total=15)) as response:
                if response.status != 200:
                    return '取消できませんでした。処理が完了済みの可能性があります。'
            job.stop_requested = True
            return '取消を受け付けました。AIや検索の応答待ちの場合、停止の反映まで時間がかかります。'
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return '停止要求の通信に失敗しました。「/stop」で再試行できます。'

    async def on_message(self, message):
        if message.author.bot or message.channel.id not in CHANNELS:
            return
        if ALLOWED_USERS and message.author.id not in ALLOWED_USERS:
            return
        text = message.content.strip()
        if not text:
            return
        channel_id = message.channel.id
        config = settings.setdefault(str(channel_id), {'model_mode': 'auto', 'think': False})
        if text == '!help':
            await message.reply('このチャンネルへの文章に返信します。\n!stop：今回の送信取消\n!model：使用モデルを表示\n!think on / off：推論設定\n!settings：設定確認\n!search 検索語：強制検索\n画像・音声・添付ファイルの解析には対応していません。')
            return
        if text == '!stop':
            job = self.jobs.get(channel_id)
            if job and job.author == message.author.id:
                await message.reply(await self.cancel_job(job))
            else:
                await message.reply('あなたが送信した処理中のメッセージはありません。')
            return
        if text == '!model':
            await message.reply('モデル Gemma 4 26B-A4B Q8_0')
            return
        if text.startswith('!model ') or text.startswith('!think '):
            command, value = text.split(maxsplit=1)
            valid = value in (('auto', '8b', '14b') if command == '!model' else ('on', 'off'))
            if not valid:
                await message.reply('Gemma 4の設定は !help で確認できます。')
                return
            config['model_mode' if command == '!model' else 'think'] = value if command == '!model' else value == 'on'
            try:
                save_settings()
            except OSError:
                await message.reply('今回の設定は反映しましたが、設定ファイルの保存に失敗しました。')
                return
            await message.reply(f'設定：モデル Gemma 4 26B-A4B Q8_0 / 推論 {"ON" if config["think"] else "OFF"}')
            return
        if text == '!settings':
            await message.reply(f'モデル Gemma 4 26B-A4B Q8_0 / 推論 {"ON" if config.get("think") else "OFF"}')
            return
        if text.startswith('!') and not text.startswith('!search '):
            await message.reply('使い方は !help で確認できます。')
            return
        search = text.startswith(('!search ', '/search '))
        question = text.split(' ', 1)[1].strip() if search else text
        await self.answer(message.author.id, message.channel, message.reply, question, search=search)

    async def answer(self, author_id, channel, reply, text, *, search):
        channel_id = channel.id
        config = settings.setdefault(str(channel_id), {'model_mode': 'auto', 'think': False})
        if self.gpu_lock.locked():
            await reply('現在、別の回答を処理中です。完了後にもう一度送信してください。この発言はAIの履歴には追加していません。')
            return
        async with self.gpu_lock:
            label, base = CHANNELS[channel_id]
            job = Job(author_id, base)
            self.jobs[channel_id] = job
            status = None
            view = StopView(self, job)
            answer = []
            completed = cancelled = False
            started_at = asyncio.get_running_loop().time()
            progress = '受付中…'
            try:
                status = await reply(f'{label}：受付中…', view=view)
                endpoint = '/search' if search else '/chat'
                payload = dict(config, request_id=job.request_id)
                payload['query' if search else 'message'] = text
                async with channel.typing():
                    async with self.ai_http.post(base + endpoint, json=payload) as response:
                        if response.status != 200:
                            raise RuntimeError(f'WebUI HTTP {response.status}')
                        # aiohttpの行読み取りで、UTF-8やTCPパケット境界に依存しない。
                        async for raw in response.content:
                            line = raw.decode('utf-8').strip()
                            if not line.startswith('data: '):
                                continue
                            event = json.loads(line[6:])
                            kind = event.get('type')
                            if kind == 'accepted':
                                job.accepted = True
                                if job.stop_requested:
                                    await self.cancel_job(job)
                            elif kind == 'token':
                                answer.append(event.get('text', ''))
                            elif kind == 'cancelled':
                                cancelled = True
                            elif kind == 'error':
                                raise RuntimeError(event.get('text', 'AI処理エラー'))
                            elif kind == 'done':
                                completed = True
                                job.finished = True
                            elif kind == 'status':
                                detail = event.get('text')
                                if detail and detail != progress:
                                    progress = detail
                                    try:
                                        await status.edit(content=f'{label}：{progress}'[:1800], view=view)
                                    except discord.HTTPException as error:
                                        print(f'Discordへの進捗表示に失敗しました: {error}')
                if cancelled:
                    await status.edit(content='送信を取り消しました。今回の発言と途中の回答はAIの履歴に残りません。修正して再送してください。Discord上の元の発言は残ります。', view=None)
                elif completed:
                    result = ''.join(answer) or '（回答本文がありませんでした）'
                    if len(result.encode('utf-16-le')) // 2 <= 1800:
                        await status.edit(content=result, view=None)
                    else:
                        await status.edit(content='回答が長いため、全文をテキストファイルで送ります。', view=None)
                        await reply(file=discord.File(io.BytesIO(result.encode('utf-8')), filename='answer.txt'))
                else:
                    raise RuntimeError('完了通知なしで接続が終了しました。取消対応版のWebUIを使っているか確認してください。')
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, discord.HTTPException) as error:
                if job.accepted and not job.finished:
                    await self.cancel_job(job)
                if isinstance(error, asyncio.TimeoutError):
                    elapsed = int(asyncio.get_running_loop().time() - started_at)
                    minutes, seconds = divmod(elapsed, 60)
                    detail = (
                        f'応答待ちがタイムアウトしました（送信から{minutes}分{seconds}秒）。'
                        f'\n最後に受け取った状態：{progress}'
                        f'\n{type(error).__name__}: {error}'
                    )
                else:
                    detail = f'処理を完了できませんでした：{type(error).__name__}: {error}'
                try:
                    if status:
                        await status.edit(content=detail[:1800], view=None)
                    else:
                        await reply(detail[:1800])
                except discord.HTTPException:
                    print('Discordへのエラー通知に失敗しました。')
            finally:
                job.finished = True
                view.stop()
                self.jobs.pop(channel_id, None)


CONFIG_PATH = Path(__file__).resolve().with_name('discord_config.json')


def load_token(config_path=CONFIG_PATH):
    try:
        config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        raise SystemExit('discord_config.json がありません。Botと同じフォルダーに置いてください。') from None
    except (ValueError, UnicodeError):
        raise SystemExit('discord_config.json の形式が不正です。半角の二重引用符とJSONの書式を確認してください。') from None
    except OSError:
        raise SystemExit('discord_config.json を読み込めません。ファイルのアクセス権を確認してください。') from None
    if not isinstance(config, dict):
        raise SystemExit('discord_config.json は { } で囲む形式で記入してください。')
    token = config.get('bot_token')
    if not isinstance(token, str) or not token.strip() or token.strip() == 'ここに再発行したBotトークンを貼り付け':
        raise SystemExit('discord_config.json の bot_token に再発行したBotトークンを記入してください。')
    return token.strip()


def main():
    if not CHANNELS:
        raise SystemExit(
            'Set DISCORD_CHANNEL_GENERAL_ID and/or DISCORD_CHANNEL_SUPPORT_ID before starting the bot.'
        )
    token = load_token()
    LocalAI().run(token)


if __name__ == '__main__':
    main()
