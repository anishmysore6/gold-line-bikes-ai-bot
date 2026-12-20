# Gold Line Bikes AI Chat Lab 🚲

ENGR-126 · Vibe Coding with AI · VCU College of Engineering · Project 17a — *Your Own Chat Window, Cloud AI*

A customer-support chatbot for a **fictional** bike shop in Richmond, Virginia. You chat with it in a web window, and you can switch between two cloud AI providers, **Groq** and **Ollama Cloud**. For each one you can pick a model, change the temperature, and edit the assistant's instructions, then ask the same question again to compare the answers and the speed.

It's built to run in **Google Colab**, using Gradio for the chat window (Colab can't show Tkinter windows).

## Features

- Two providers in one window: **Groq** and **Ollama Cloud**
- The model list is fetched live from each provider, so you only see models your account can really use. Groq's speech and safety models (whisper, tts, playai, orpheus, guard) are hidden because they can't chat.
- A **temperature** slider (0 = focused, 2 = creative)
- An editable **system instructions** box, saved to a file so it survives restarts
- Streaming answers, with a collapsible "🧠 Model's thinking" bubble for reasoning models. The thinking is shown but never saved to the conversation history.
- A status bar showing provider, model, state, and **speed**. When the provider reports it, the speed is real tokens per second. Otherwise it's an approximate chunks-per-second estimate.
- Plain-English error messages (missing key, timeout, rate limit, unknown model, server problems), with the technical details written to a log file
- Sample questions you can click to try

## Requirements

- A Google account for Colab (or any Python environment, with the keys set as environment variables)
- Free API keys from both providers:
  - **Groq**: <https://console.groq.com/keys>
  - **Ollama Cloud**: <https://ollama.com/settings/keys>
- Python packages: `gradio`, `groq`, `ollama`, and `httpx` (installed automatically with the other two). Run this in the install cell above the app cell:

  ```
  pip install gradio groq ollama
  ```

  The chat window uses `gr.Chatbot(type="messages")`. If a newer Gradio release complains about that setting, install an older one, for example `pip install "gradio<6"`.

## Setup in Colab

1. Run the install cell.
2. Add two **Colab Secrets** (the 🔑 key icon in the left sidebar):

   | Secret name | Where to get it |
   |-------------|-----------------|
   | `GROQ_API_KEY` | console.groq.com/keys |
   | `OLLAMA_API_KEY` | ollama.com/settings/keys |

   Switch **Notebook access ON** for both.

3. Run the app cell. It prints whether each key was found (`found ✅` or `MISSING ❌`, never the key itself), and the chat window appears underneath the cell.

Outside Colab, set `GROQ_API_KEY` and `OLLAMA_API_KEY` as environment variables instead.

## Using the app

1. Pick an **AI provider**. The model list fills in automatically (click **🔄 Refresh Models** to reload it). A sensible default is pre-selected: a `gpt-oss` model on Groq and a `gemma` model on Ollama Cloud.
2. Set the **temperature** if you want.
3. Type a customer question and press Enter or click **Send ➤**, or click one of the sample questions.
4. Switch provider or model and ask the same thing again to compare.

While an answer is streaming, the provider, model, and buttons are locked so nothing changes mid-answer. If a request fails, the failed turn isn't added to the history, and your message is put back in the text box so you can retry.

### Editing the assistant's instructions

The box on the right holds the **system instructions**, the rules the assistant follows. Edit them and click **💾 Save Instructions**. This saves to `system_instructions.txt` and starts a new chat. **🧹 Clear Chat** starts a new conversation without changing the instructions.

The default instructions tell the assistant to:

- be friendly, professional, and concise,
- **never invent** prices, stock, discounts, hours, return policies, warranties, or delivery promises,
- only state shop facts from the `APPROVED SHOP INFORMATION` section (empty by default),
- say it doesn't know and suggest contacting the shop when asked about anything not listed,
- never claim it placed an order, issued a refund, or checked live inventory.

To give the bot real facts to work with, add them under `APPROVED SHOP INFORMATION` and save.

## Changing Gold Line Bikes to a different business

Nothing in the app is tied to bikes except some text. To turn it into a support bot for something else (a bakery, a gym, a school club, a phone repair shop), change the items below. Steps 1 and 2 are the ones that matter most, and step 1 needs no code at all.

### 1. The instructions (no code needed)

The assistant's whole personality and knowledge comes from the system instructions. In the app, replace the text in the **System instructions** box and click **💾 Save Instructions**. Or edit `system_instructions.txt` directly and re-run the app cell.

Keep the same structure as the default, since it's what stops the bot from making things up:

```
You are the customer-support assistant for Maple Street Bakery, a bakery in Richmond, Virginia.

HOW TO BEHAVE
- Be friendly, professional, concise, and helpful.
- Help with cakes, bread, ordering, allergies, and general baking topics.
- Keep answers short: a few sentences or a short list.

BUSINESS INFORMATION RULES
- Never invent prices, stock, discounts, hours, policies, or any other business-specific fact.
- Only state Maple Street Bakery facts that appear in the APPROVED SHOP INFORMATION section below.
- If a customer asks about something not listed below, say you don't have that information and suggest contacting the shop directly.
- When you give general advice, make it clear it is general advice, not a shop policy.
- You cannot take real actions. Never say you placed an order or issued a refund.

APPROVED SHOP INFORMATION
- Open Tuesday to Saturday, 7 am to 3 pm.
- Custom cakes need 3 days' notice.
```

Put every real fact about your business under `APPROVED SHOP INFORMATION`, one per line. The bot will only state business facts from that list. Replace the example facts above with your own, and only include facts that are true for your business.

### 2. The sample questions

Near the top of the script, edit the `SAMPLE_QUESTIONS` list so the clickable examples fit your business:

```python
SAMPLE_QUESTIONS = [
    "Do you have any gluten-free options?",
    "How far ahead do I need to order a birthday cake?",
    "What are your opening hours?",
    "How much does a dozen cookies cost?",
]
```

Mixing in a question the bot *can't* answer from your approved info (like the price above, if you didn't list one) is a good test that it says "I don't have that information" instead of guessing.

### 3. The window title and heading

In the section called `9. THE WINDOW`, change these two places:

- `gr.Blocks(title="Gold Line Bikes AI Chat Lab")` is the browser tab title.
- The `gr.Markdown("# 🚲 Gold Line Bikes AI Chat Lab\n" ...)` heading and the line under it that says it's a *fictional* Richmond, VA bike shop. Update the name, the emoji, and the description. Keep "fictional" in there if the business isn't real.

### 4. The built-in default instructions (optional)

`DEFAULT_INSTRUCTIONS` in the code is only used to create `system_instructions.txt` when that file **doesn't exist yet**. Once the file exists, the app always reads the file and ignores the default in the code. So:

- If you edited the instructions in the app (step 1), you're already done.
- If you want the code itself to start new copies with your business, paste your new instructions into `DEFAULT_INSTRUCTIONS`, **and** delete `system_instructions.txt` so it gets regenerated.

### 5. The comments at the top (optional)

The header comment (`Gold Line Bikes AI Chat Lab — ENGR-126 Project 17a`) and the README title are only labels. Rename them if you like.

### Quick checklist

| Change | Where | Required? |
|--------|-------|-----------|
| Business name, topics, rules, facts | System instructions box or `system_instructions.txt` | Yes |
| Clickable examples | `SAMPLE_QUESTIONS` in the code | Recommended |
| Tab title and page heading | `gr.Blocks(title=...)` and `gr.Markdown(...)` in the window section | Recommended |
| Starting instructions for new copies | `DEFAULT_INSTRUCTIONS` (and delete `system_instructions.txt`) | Optional |
| File header comments | Top of the script | Optional |

Provider settings, temperature, models, and logging don't need to change for a new business.

## Files

All of these are created in the same folder as the notebook:

| File | What it is |
|------|------------|
| `config.json` | Non-secret settings (created with defaults if missing) |
| `system_instructions.txt` | The assistant's instructions (created with defaults if missing) |
| `chat_lab.log` | Log of finished answers (provider, model, speed) and error details, with API keys scrubbed out |

### `config.json` settings

```json
{
  "default_provider": "Groq",
  "default_temperature": 0.3,
  "ollama_host": "https://ollama.com",
  "request_timeout_seconds": 60
}
```

| Setting | Meaning |
|---------|---------|
| `default_provider` | Provider selected when the app opens (`Groq` or `Ollama Cloud`) |
| `default_temperature` | Starting value of the temperature slider |
| `ollama_host` | Ollama's cloud API address |
| `request_timeout_seconds` | How long to wait for a provider before giving up |

If `config.json` is missing or broken, the app falls back to these defaults.

## Security notes

- **API keys are never written in the code**, printed, shown in the window, or saved to the log. Any key that shows up inside an error message is replaced with `[hidden]` first.
- The app launches with `share=True`, which also prints a **temporary public link**. Anyone who has that link can chat with your bot, and those chats use **your** API keys and quotas. Don't post the link publicly. To keep it private, change the last line to `demo.launch(share=False)`.
- Don't paste your keys into the code or commit them to GitHub.

## Troubleshooting

| What you see | What to do |
|--------------|------------|
| `MISSING ❌` for a key | Add the Colab Secret with the exact name, turn on Notebook access, then re-run the app cell |
| "rejected the API key" (401/403) | The key is wrong, expired, or has extra characters. Create a new one and update the secret. |
| "rate limit or usage quota reached" (429) | Wait a minute, or switch to the other provider |
| "That model isn't available" (404) | Click **Refresh Models** and pick another |
| "doesn't accept that temperature setting" | Set the temperature back to the default (0.3) |
| "took too long to answer" | Try again, or raise `request_timeout_seconds` |
| Empty answer | Try again, or pick a different model |
| Chat window is gone after re-running | Re-running the cell closes the old window and opens a new one |
| Model list is empty | Check the key and your internet connection, then click **Refresh Models** |
