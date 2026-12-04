"""The three chat platforms, differing only in name and message limits.

The protocol work lives in `base.GatewaySurface`; these classes are the translation seam PLAN.md
§9.5 asks for. Telegram's 4096 and Discord's 2000 are hard API limits; Slack's 4000 leaves room
for its block envelope. Markdown support differs, so `rich_markdown` tells the renderer what it
may emit.
"""

from __future__ import annotations

from hermes.surfaces.gateways.base import GatewaySurface


class TelegramGateway(GatewaySurface):
    name = "telegram"
    max_message_chars = 4096
    rich_markdown = False


class DiscordGateway(GatewaySurface):
    name = "discord"
    max_message_chars = 2000
    rich_markdown = True


class SlackGateway(GatewaySurface):
    name = "slack"
    max_message_chars = 4000
    rich_markdown = True
