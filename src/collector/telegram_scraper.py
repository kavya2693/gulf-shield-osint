"""
Telegram Public Channel Scraper for Arabic OSINT
Collects posts from public Arabic-language Telegram channels.
"""

import os
import json
import asyncio
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger
from telethon import TelegramClient
from telethon.tl.functions.messages import GetHistoryRequest

load_dotenv()

# Default public channels covering Gulf/Middle East conflict reporting
DEFAULT_CHANNELS = [
    # Add your target public channels here
    # These are examples - replace with real public channels
    # "channel_username_1",
    # "channel_username_2",
]


class TelegramOSINTCollector:
    """Collects posts from public Arabic Telegram channels."""

    def __init__(self, api_id=None, api_hash=None, session_name="osint_session"):
        self.api_id = api_id or os.getenv("TELEGRAM_API_ID")
        self.api_hash = api_hash or os.getenv("TELEGRAM_API_HASH")

        if not self.api_id or not self.api_hash:
            raise ValueError(
                "Telegram API credentials required. "
                "Set TELEGRAM_API_ID and TELEGRAM_API_HASH in .env file. "
                "Get them from https://my.telegram.org"
            )

        self.client = TelegramClient(session_name, int(self.api_id), self.api_hash)
        self.output_dir = Path("data/raw/telegram")
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def connect(self):
        """Connect to Telegram."""
        await self.client.start()
        logger.info("Connected to Telegram")

    async def collect_channel(self, channel_username, max_messages=5000, days_back=30):
        """Collect messages from a single public channel."""
        try:
            entity = await self.client.get_entity(channel_username)
            logger.info(f"Collecting from: {entity.title} (@{channel_username})")
        except Exception as e:
            logger.error(f"Cannot access @{channel_username}: {e}")
            return []

        messages = []
        offset_date = datetime.now()
        cutoff_date = datetime.now() - timedelta(days=days_back)
        total = 0

        while total < max_messages:
            batch = await self.client(GetHistoryRequest(
                peer=entity,
                offset_id=0,
                offset_date=offset_date,
                add_offset=total,
                limit=100,
                max_id=0,
                min_id=0,
                hash=0,
            ))

            if not batch.messages:
                break

            for msg in batch.messages:
                if msg.date.replace(tzinfo=None) < cutoff_date:
                    logger.info(f"Reached cutoff date for @{channel_username}")
                    total = max_messages  # break outer loop
                    break

                if msg.message:  # only text messages
                    messages.append({
                        "id": msg.id,
                        "channel": channel_username,
                        "text": msg.message,
                        "date": msg.date.isoformat(),
                        "views": msg.views or 0,
                        "forwards": msg.forwards or 0,
                        "has_media": msg.media is not None,
                        "reply_to": msg.reply_to.reply_to_msg_id if msg.reply_to else None,
                    })

            total += len(batch.messages)
            logger.info(f"  @{channel_username}: collected {total} messages")

            if len(batch.messages) < 100:
                break

            await asyncio.sleep(1)  # rate limiting

        logger.info(f"Total from @{channel_username}: {len(messages)} text messages")
        return messages

    async def collect_all(self, channels=None, max_messages=5000, days_back=30):
        """Collect from all configured channels."""
        channels = channels or DEFAULT_CHANNELS

        if not channels:
            logger.warning("No channels configured. Add channels to DEFAULT_CHANNELS or pass them as argument.")
            return []

        await self.connect()
        all_messages = []

        for channel in channels:
            msgs = await self.collect_channel(channel, max_messages, days_back)
            all_messages.extend(msgs)
            await asyncio.sleep(2)  # pause between channels

        # Save raw data
        output_file = self.output_dir / f"raw_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_messages, f, ensure_ascii=False, indent=2)

        logger.info(f"Saved {len(all_messages)} messages to {output_file}")
        await self.client.disconnect()
        return all_messages

    async def disconnect(self):
        """Disconnect from Telegram."""
        await self.client.disconnect()


async def main():
    """Run the collector."""
    collector = TelegramOSINTCollector()

    # Add your channels here
    channels = [
        # "your_channel_1",
        # "your_channel_2",
    ]

    messages = await collector.collect_all(channels=channels, days_back=30)
    print(f"\nCollected {len(messages)} messages total")


if __name__ == "__main__":
    asyncio.run(main())
