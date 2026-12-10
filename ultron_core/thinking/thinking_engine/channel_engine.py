"""
Channel engine for the thinking engine.

Provides channel definitions, channel types, channel messages, channel
subscriptions, and channel configuration with full data structures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, List
import time
import uuid


@dataclass
class ChannelDefinition:
    """A single channel definition."""

    channel_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    channel_type: str = "broadcast"  # broadcast, point_to_point, multicast
    topic: str = ""
    description: Optional[str] = None
    enabled: bool = True
    max_subscribers: int = 100
    max_message_size: int = 1_048_576  # 1 MiB
    retention_seconds: int = 3600
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "name": self.name,
            "channel_type": self.channel_type,
            "topic": self.topic,
            "description": self.description,
            "enabled": self.enabled,
            "max_subscribers": self.max_subscribers,
            "max_message_size": self.max_message_size,
            "retention_seconds": self.retention_seconds,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelDefinition":
        return cls(
            channel_id=data.get("channel_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            channel_type=data.get("channel_type", "broadcast"),
            topic=data.get("topic", ""),
            description=data.get("description"),
            enabled=data.get("enabled", True),
            max_subscribers=data.get("max_subscribers", 100),
            max_message_size=data.get("max_message_size", 1_048_576),
            retention_seconds=data.get("retention_seconds", 3600),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelDefinition):
            return NotImplemented
        return self.channel_id == other.channel_id

    def __hash__(self) -> int:
        return hash(self.channel_id)

    def __str__(self) -> str:
        return f"ChannelDefinition({self.name}, type={self.channel_type}, topic={self.topic})"


@dataclass
class ChannelMessage:
    """A message sent on a channel."""

    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    channel_id: str = ""
    sender_id: str = ""
    payload: Any = None
    timestamp: str = ""
    message_type: str = "data"
    priority: int = 0
    properties: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "channel_id": self.channel_id,
            "sender_id": self.sender_id,
            "payload": str(self.payload) if self.payload is not None else None,
            "timestamp": self.timestamp,
            "message_type": self.message_type,
            "priority": self.priority,
            "properties": self.properties,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelMessage":
        return cls(
            message_id=data.get("message_id", str(uuid.uuid4())[:16]),
            channel_id=data.get("channel_id", ""),
            sender_id=data.get("sender_id", ""),
            payload=data.get("payload"),
            timestamp=data.get("timestamp", ""),
            message_type=data.get("message_type", "data"),
            priority=data.get("priority", 0),
            properties=data.get("properties", {}),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelMessage):
            return NotImplemented
        return self.message_id == other.message_id

    def __hash__(self) -> int:
        return hash(self.message_id)

    def __str__(self) -> str:
        return f"ChannelMessage(channel={self.channel_id[:8]}, type={self.message_type})"


@dataclass
class ChannelSubscription:
    """A subscription to a channel."""

    subscription_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    channel_id: str = ""
    subscriber_id: str = ""
    subscribed_at: str = ""
    unsubscribed_at: Optional[str] = None
    is_active: bool = True
    filter_expression: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subscription_id": self.subscription_id,
            "channel_id": self.channel_id,
            "subscriber_id": self.subscriber_id,
            "subscribed_at": self.subscribed_at,
            "unsubscribed_at": self.unsubscribed_at,
            "is_active": self.is_active,
            "filter_expression": self.filter_expression,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelSubscription":
        return cls(
            subscription_id=data.get("subscription_id", str(uuid.uuid4())[:16]),
            channel_id=data.get("channel_id", ""),
            subscriber_id=data.get("subscriber_id", ""),
            subscribed_at=data.get("subscribed_at", ""),
            unsubscribed_at=data.get("unsubscribed_at"),
            is_active=data.get("is_active", True),
            filter_expression=data.get("filter_expression"),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelSubscription):
            return NotImplemented
        return self.subscription_id == other.subscription_id

    def __hash__(self) -> int:
        return hash(self.subscription_id)

    def __str__(self) -> str:
        return f"ChannelSubscription(subscriber={self.subscriber_id[:8]}, active={self.is_active})"


@dataclass
class ChannelHub:
    """A hub of channels and subscriptions."""

    hub_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    channels: dict[str, ChannelDefinition] = field(default_factory=dict)
    subscriptions: dict[str, ChannelSubscription] = field(default_factory=dict)
    messages: list[ChannelMessage] = field(default_factory=list)

    def add_channel(self, channel: ChannelDefinition) -> None:
        """Add a channel to the hub."""
        self.channels[channel.channel_id] = channel

    def add_subscription(self, subscription: ChannelSubscription) -> None:
        """Add a subscription to the hub."""
        self.subscriptions[subscription.subscription_id] = subscription

    def remove_channel(self, channel_id: str) -> bool:
        """Remove a channel. Returns True if removed."""
        if channel_id in self.channels:
            del self.channels[channel_id]
            return True
        return False

    def get_channel(self, channel_id: str) -> Optional[ChannelDefinition]:
        """Get a channel by ID."""
        return self.channels.get(channel_id)

    def get_subscriptions_for(self, channel_id: str) -> list[ChannelSubscription]:
        """Get all subscriptions for a channel."""
        return [s for s in self.subscriptions.values() if s.channel_id == channel_id]

    def publish(self, message: ChannelMessage) -> None:
        """Publish a message to the hub."""
        self.messages.append(message)

    def channel_count(self) -> int:
        """Return the number of channels."""
        return len(self.channels)

    def subscription_count(self) -> int:
        """Return the number of subscriptions."""
        return len(self.subscriptions)

    def message_count(self) -> int:
        """Return the number of messages."""
        return len(self.messages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hub_id": self.hub_id,
            "name": self.name,
            "channels": {cid: c.to_dict() for cid, c in self.channels.items()},
            "subscriptions": {sid: s.to_dict() for sid, s in self.subscriptions.items()},
            "messages": [m.to_dict() for m in self.messages],
            "channel_count": self.channel_count(),
            "subscription_count": self.subscription_count(),
            "message_count": self.message_count(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelHub":
        return cls(
            hub_id=data.get("hub_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            channels={cid: ChannelDefinition.from_dict(c) for cid, c in data.get("channels", {}).items()},
            subscriptions={sid: ChannelSubscription.from_dict(s) for sid, s in data.get("subscriptions", {}).items()},
            messages=[ChannelMessage.from_dict(m) for m in data.get("messages", [])],
        )

    def clone(self) -> "ChannelHub":
        return ChannelHub.from_dict(self.to_dict())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelHub):
            return NotImplemented
        return self.hub_id == other.hub_id

    def __hash__(self) -> int:
        return hash(self.hub_id)

    def __str__(self) -> str:
        return f"ChannelHub({self.name}, channels={self.channel_count()}, subs={self.subscription_count()})"


@dataclass
class ChannelConfig:
    """Channel engine configuration."""

    config_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    name: str = ""
    max_channels: int = 1000
    max_subscriptions: int = 10_000
    max_messages: int = 100_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_id": self.config_id,
            "name": self.name,
            "max_channels": self.max_channels,
            "max_subscriptions": self.max_subscriptions,
            "max_messages": self.max_messages,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChannelConfig":
        return cls(
            config_id=data.get("config_id", str(uuid.uuid4())[:16]),
            name=data.get("name", ""),
            max_channels=data.get("max_channels", 1000),
            max_subscriptions=data.get("max_subscriptions", 10_000),
            max_messages=data.get("max_messages", 100_000),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ChannelConfig):
            return NotImplemented
        return self.config_id == other.config_id

    def __hash__(self) -> int:
        return hash(self.config_id)

    def __str__(self) -> str:
        return f"ChannelConfig({self.name}, max_channels={self.max_channels})"


__all__ = [
    "ChannelDefinition",
    "ChannelMessage",
    "ChannelSubscription",
    "ChannelHub",
    "ChannelConfig",
]