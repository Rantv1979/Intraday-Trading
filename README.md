# Rantv Intraday Terminal and Trading Agent

| File | Purpose |
|---|---|
| `trading_app_updated.py` | Streamlit terminal (scanner, strategies, paper trading) |
| `trading_agent.py` | Paper-trading agent that reuses the app's strategies, adds safety rules and an optional AI veto |
| `requirements.txt` | Python packages |
| `.gitignore` | Keeps secrets and trade data out of Git |

**Paper trading only.** The agent never sends a broker order. Nothing here is financial advice.

## Install

    pip install -r requirements.txt

## Check the setup (no login needed, made-up prices)

    python trading_agent.py demo

## Run the app

    streamlit run trading_app_updated.py

## Audit an exported trade history

    python trading_agent.py report --csv trade_history.csv

## Run the agent with live data

The Kite access token changes daily.

macOS / Linux:

    export KITE_API_KEY="..."
    export KITE_API_SECRET="..."
    export KITE_ACCESS_TOKEN="..."
    python trading_agent.py run

Windows PowerShell:

    $env:KITE_API_KEY="..."
    $env:KITE_API_SECRET="..."
    $env:KITE_ACCESS_TOKEN="..."
    python trading_agent.py run

For the AI veto, also set `ANTHROPIC_API_KEY` and use `python trading_agent.py run --ai` (API usage is billed separately).

## Secrets

Never put keys in a code file. On Streamlit Community Cloud use the app's Secrets settings. On your own computer use environment variables or `.streamlit/secrets.toml` (ignored by Git).

## Notes

- The agent keeps its own journal in `data/agent_journal.db`, separate from the app.
- It needs a computer that stays on during market hours and does not check exchange holidays.
- Square-off time is 15:10 IST. Recheck it when exchange or broker timings change.
