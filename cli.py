#!/usr/bin/env python3
"""
CLI Interface — talk to both assistants side-by-side in the terminal.
Usage:
  python cli.py                  # interactive dual-chat mode
  python cli.py --single oss     # talk to OSS only
  python cli.py --single frontier
"""

import os
import sys
import argparse
import requests
import uuid
from typing import Optional

OSS_URL      = os.getenv("OSS_URL",      "http://localhost:5001")
FRONTIER_URL = os.getenv("FRONTIER_URL", "http://localhost:5002")

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
PURPLE = "\033[95m"
CYAN   = "\033[96m"
GRAY   = "\033[90m"
YELLOW = "\033[93m"
RED    = "\033[91m"


def chat(url: str, message: str, session_id: str) -> dict:
    r = requests.post(
        f"{url}/chat",
        json={"message": message, "session_id": session_id},
        timeout=90,
    )
    r.raise_for_status()
    return r.json()


def check_health(url: str, label: str) -> bool:
    try:
        r = requests.get(f"{url}/health", timeout=5)
        d = r.json()
        print(f"  {CYAN}✓ {label}{RESET} — {d['model']} ({d['provider']})")
        return True
    except Exception as e:
        print(f"  {RED}✗ {label}{RESET} — unreachable ({e})")
        return False


def dual_chat():
    oss_sid      = f"cli_oss_{uuid.uuid4().hex[:8]}"
    frontier_sid = f"cli_frontier_{uuid.uuid4().hex[:8]}"

    print(f"\n{BOLD}{'─'*60}{RESET}")
    print(f"{BOLD}  AI Assistant Benchmark — Dual Chat Mode{RESET}")
    print(f"{'─'*60}")
    print("\nChecking backends…")
    oss_ok      = check_health(OSS_URL,      "OSS (Qwen2.5)")
    frontier_ok = check_health(FRONTIER_URL, "Frontier (Claude)")

    if not (oss_ok or frontier_ok):
        print(f"\n{RED}Both backends offline. Start them with: docker-compose up{RESET}\n")
        sys.exit(1)

    print(f"\n{GRAY}Commands: /reset · /quit · /history{RESET}")
    print(f"{'─'*60}\n")

    while True:
        try:
            user_input = input(f"{BOLD}{CYAN}You ❯{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            print("Bye!")
            break
        if user_input == "/reset":
            for url, sid, label in [(OSS_URL, oss_sid, "OSS"), (FRONTIER_URL, frontier_sid, "Frontier")]:
                try:
                    requests.post(f"{url}/reset", json={"session_id": sid}, timeout=5)
                    print(f"  {GRAY}↺ {label} session reset{RESET}")
                except Exception:
                    pass
            oss_sid      = f"cli_oss_{uuid.uuid4().hex[:8]}"
            frontier_sid = f"cli_frontier_{uuid.uuid4().hex[:8]}"
            continue
        if user_input == "/history":
            for url, sid, label, col in [(OSS_URL, oss_sid, "OSS", GREEN), (FRONTIER_URL, frontier_sid, "Frontier", PURPLE)]:
                try:
                    r = requests.get(f"{url}/history?session_id={sid}", timeout=5)
                    msgs = r.json()["history"]
                    print(f"\n{col}{BOLD}{label} history ({len(msgs)} messages){RESET}")
                    for m in msgs[-6:]:
                        role = "You" if m["role"]=="user" else label
                        print(f"  {GRAY}{role}:{RESET} {m['content'][:100]}")
                except Exception:
                    pass
            continue

        # Query both in parallel-ish (sequential for simplicity in CLI)
        print()
        if oss_ok:
            try:
                d = chat(OSS_URL, user_input, oss_sid)
                print(f"{GREEN}{BOLD}OSS (Qwen2.5){RESET}  {GRAY}[{d.get('latency_ms',0)}ms · {d.get('usage',{}).get('total_tokens','?')} tok]{RESET}")
                print(f"  {d['reply']}\n")
            except Exception as e:
                print(f"{GREEN}OSS{RESET}  {RED}Error: {e}{RESET}\n")

        if frontier_ok:
            try:
                d = chat(FRONTIER_URL, user_input, frontier_sid)
                print(f"{PURPLE}{BOLD}Frontier (Claude){RESET}  {GRAY}[{d.get('latency_ms',0)}ms · {d.get('usage',{}).get('total_tokens','?')} tok]{RESET}")
                print(f"  {d['reply']}\n")
            except Exception as e:
                print(f"{PURPLE}Frontier{RESET}  {RED}Error: {e}{RESET}\n")

        print(f"{GRAY}{'─'*60}{RESET}")


def single_chat(target: str):
    url   = OSS_URL if target == "oss" else FRONTIER_URL
    label = "OSS (Qwen2.5)" if target == "oss" else "Frontier (Claude)"
    color = GREEN if target == "oss" else PURPLE
    sid   = f"cli_{target}_{uuid.uuid4().hex[:8]}"

    print(f"\n{BOLD}{color}{label}{RESET} — single chat mode")
    check_health(url, label)
    print(f"{GRAY}/reset · /quit{RESET}\n")

    while True:
        try:
            user_input = input(f"{BOLD}{CYAN}You ❯{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input: continue
        if user_input == "/quit": break
        if user_input == "/reset":
            requests.post(f"{url}/reset", json={"session_id": sid}, timeout=5)
            sid = f"cli_{target}_{uuid.uuid4().hex[:8]}"
            print(f"  {GRAY}↺ reset{RESET}")
            continue

        try:
            d = chat(url, user_input, sid)
            print(f"\n{color}{BOLD}{label}{RESET}  {GRAY}[{d.get('latency_ms',0)}ms]{RESET}")
            print(f"  {d['reply']}\n")
        except Exception as e:
            print(f"{RED}Error: {e}{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Assistant CLI")
    parser.add_argument("--single", choices=["oss", "frontier"], help="Talk to one model only")
    args = parser.parse_args()

    if args.single:
        single_chat(args.single)
    else:
        dual_chat()
