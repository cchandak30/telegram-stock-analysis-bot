# Technical Analysis Telegram Bot

A Telegram front-end for `research/technical_analysis.py`: users send a stock
symbol, the bot pulls the chart via AngelOne SmartAPI, computes trend /
support-resistance / chart patterns, and replies with a chart image plus an
AI-written technical read.

## How it's architected (read this before exposing it publicly)

- **One shared AngelOne session for the whole bot process.** Every user's
  request authenticates as *your* SmartAPI account — there is no per-user
  broker login. This means:
  - Your account's rate limits and standing are shared across everyone who
    uses the bot. The bot enforces a 25-second per-chat cooldown and caps
    concurrent analyses at 2 to protect against a burst of requests getting
    your account throttled or flagged.
  - **Check AngelOne SmartAPI's terms of service** before making this
    available to a group or the public — personal API access being used to
    serve data to many third parties may not be within what a personal-use
    key permits. This is on you to confirm; it isn't something I can verify.
- **No user ever sees or needs your AngelOne credentials.** They only talk to
  the bot; your `.env` never leaves the server it runs on.
- **The AI step reasons over numbers already computed** (trend, levels,
  patterns), not a source of additional trading signal itself. It writes two
  parts: an itemized factual breakdown, then a distinct "AI Analyst's Read"
  that synthesizes confluence/divergence across the signals — but every
  number in both parts must come verbatim from the computed data (verified by
  diffing AI output against the underlying summary in testing), and it never
  gives a buy/sell call or unconditional price target.
- **No vision, no live news — tested, not just unimplemented.** Sending a
  chart image to this Groq account's models fails outright (no working vision
  model available). `groq/compound`'s built-in web-search tool 403s the
  moment it tries to actually search. Both were verified empirically before
  being left out — see the main `README.md` for details. Don't work around
  this by prompting harder for "recent news"; no LLM can know real events
  from the last 7 days without genuine retrieval, and it will confidently
  fabricate headlines instead of admitting it doesn't know.

## 1. Create the bot (you have to do this — it needs your Telegram account)

1. Open Telegram, search for **@BotFather**, start a chat.
2. Send `/newbot`.
3. Give it a name (shown to users) and a username (must end in `bot`, e.g.
   `my_ta_bot`).
4. BotFather replies with a token like `123456789:AAH...` — copy it.
5. Paste it into `.env` at the project root:
   ```
   TELEGRAM_BOT_TOKEN=123456789:AAH...
   ```

Optional but recommended for a public bot:
- `/setdescription` and `/setabouttext` in BotFather to explain what it does.
- `/setjoingroups` if you want it usable in group chats (enabled by default).
- `/setprivacy` → **Disable** if you want it to respond to any message in a
  group, not just ones that @-mention it or use `/` commands.

## 2. Run it

```bash
pip install -r requirements.txt
python telegram_bot/bot.py
```

This runs in the foreground with long-polling — no inbound webhook or public
URL needed. Stop with Ctrl+C.

## 3. Try it

In Telegram, message your bot:
- `/start` — welcome message
- `RELIANCE` or `/ta RELIANCE` — full analysis
- `/ta TCS 1d 400` — interval and days-back override (default `1d`, `300`)

## 4. Keeping it running 24/7

`python telegram_bot/bot.py` only runs while that process is alive. For a bot
"live for everyone", you need it running continuously somewhere, e.g.:
- A small always-on VPS with the process managed by `systemd` or `pm2`
- Railway / Render (free tiers exist; deploy as a background worker, not a web
  service, since this doesn't listen on a port)
- Your own machine, if you're comfortable leaving it running (a Windows
  Scheduled Task or NSSM service to survive reboots/logouts)

Whichever you choose, `.env` needs to exist on that host — it is **not** in
this git repo (see `.gitignore`) and must be set up separately on each
machine that runs the bot.

## Limits worth knowing

- Chart pattern detection is rule-based shape-matching against textbook
  patterns, not a trained/validated predictor — it has not been backtested
  for how often these patterns actually resolve the way textbooks describe.
- This is a description of chart structure, not investment advice or a
  recommendation to buy or sell — the bot says this in `/start` too.
