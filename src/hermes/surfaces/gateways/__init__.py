"""Chat gateways: a surface over one channel, with a client protocol instead of a vendor SDK."""

from hermes.surfaces.gateways.base import GatewaySurface
from hermes.surfaces.gateways.client import CallbackGatewayClient, GatewayClient, GatewayMessage
from hermes.surfaces.gateways.platforms import DiscordGateway, SlackGateway, TelegramGateway

__all__ = [
    "CallbackGatewayClient",
    "DiscordGateway",
    "GatewayClient",
    "GatewayMessage",
    "GatewaySurface",
    "SlackGateway",
    "TelegramGateway",
]
