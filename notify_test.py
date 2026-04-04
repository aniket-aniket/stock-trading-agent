"""
notify_test.py — Standalone notification channel tester.

Run with:
    python notify_test.py

This script sends a test message to every configured notification channel
and prints a clear pass/fail summary.  No real trades are made.

Configure channels by setting the relevant env vars in your .env file:

    TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
    EMAIL_FROM / EMAIL_PASSWORD / EMAIL_TO
    PUSHOVER_USER_KEY / PUSHOVER_API_TOKEN
"""

import sys
import os

# Allow running from the project root without installing the package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

load_dotenv()  # pick up .env from the current directory

from tools.notifier import Notifier


def main():
    print("=" * 60)
    print("  Stock Trading Agent — Notification Channel Test")
    print("=" * 60)

    n = Notifier()
    channels = n.active_channels()

    if not channels:
        print("\n[WARNING] No notification channels are configured.\n")
        print("To enable a channel, set the relevant env vars in your .env file:")
        print()
        print("  Telegram  : TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID")
        print("  Email     : EMAIL_FROM + EMAIL_PASSWORD + EMAIL_TO")
        print("  Pushover  : PUSHOVER_USER_KEY + PUSHOVER_API_TOKEN")
        print()
        print("See .env.example for details.")
        sys.exit(0)

    print(f"\nConfigured channels: {', '.join(channels)}")
    print("\nSending test message to all channels...\n")

    results = n.send_test()

    # Print results
    passed = []
    failed = []

    for channel, ok in results.items():
        status = "PASS" if ok else "FAIL"
        symbol = "+" if ok else "x"
        print(f"  [{symbol}] {channel:<12} {status}")
        (passed if ok else failed).append(channel)

    print()
    print("-" * 60)
    if failed:
        print(f"  {len(passed)} channel(s) OK, {len(failed)} failed: {', '.join(failed)}")
        print()
        print("  Troubleshooting tips:")
        if "telegram" in failed:
            print("  - Telegram: make sure you sent /start to your bot first")
            print("    and that TELEGRAM_CHAT_ID is your personal chat ID,")
            print("    not the bot's ID.")
        if "email" in failed:
            print("  - Email: ensure you are using a Gmail App Password")
            print("    (not your regular password) and that 2FA is enabled.")
        if "pushover" in failed:
            print("  - Pushover: verify both PUSHOVER_USER_KEY and")
            print("    PUSHOVER_API_TOKEN are correct.")
        sys.exit(1)
    else:
        print(f"  All {len(passed)} channel(s) working correctly.")
        print()
        print("  Your trading agent will now send you notifications for:")
        print("    - Every BUY and SELL order executed")
        print("    - Risk alerts when daily loss limit is breached")
        print("    - Session summary at the end of each trading session")
        print("    - Price alerts on buy/sell signal thresholds")
        sys.exit(0)


if __name__ == "__main__":
    main()
