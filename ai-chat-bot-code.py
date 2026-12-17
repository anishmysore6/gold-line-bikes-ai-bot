# =====================================================================
#  Gold Line Bikes AI Chat Lab  —  ENGR-126 Project 17a (Colab version)
# =====================================================================
#  A customer-support chatbot for a FICTIONAL Richmond, VA bike shop.
#  You can switch between two cloud AI providers (Groq and Ollama Cloud),
#  pick a model, change the temperature, and edit the assistant's
#  instructions — all from one web window that opens below this cell.
#
#  SETUP (do this once, before running this cell):
#    1. Run the install cell above.
#    2. Add two Colab Secrets (key icon in the left sidebar):
#         GROQ_API_KEY    -> from https://console.groq.com/keys
#         OLLAMA_API_KEY  -> from https://ollama.com/settings/keys
#       and switch "Notebook access" ON for both.
#    3. Run this cell. The chat window appears underneath it.
#
#  API keys are NEVER written in this code, printed, shown in the window,
#  or written to the log file.
# =====================================================================

import os
import json
import time
import logging

import httpx                      # network library used by both SDKs
import gradio as gr               # builds the chat window
import groq                       # official Groq SDK (error classes)
from groq import Groq             # official Groq SDK (client)
from ollama import Client as OllamaClient, ResponseError   # official Ollama SDK


# ---------------------------------------------------------------------
# 1. SETTINGS AND FILE NAMES
# ---------------------------------------------------------------------
CONFIG_FILE = "config.json"                  # non-secret settings
INSTRUCTIONS_FILE = "system_instructions.txt"  # the assistant's rules
LOG_FILE = "chat_lab.log"                    # error details (no secrets)

DEFAULT_CONFIG = {
    "default_provider": "Groq",
    "default_temperature": 0.3,
    "ollama_host": "https://ollama.com",     # Ollama's cloud API address
    "request_timeout_seconds": 60,
}

PROVIDERS = ["Groq", "Ollama Cloud"]

# Groq's model list also contains speech and safety models that can't chat.
# Any model id containing one of these words is hidden from the dropdown.
GROQ_NON_CHAT_WORDS = ["whisper", "tts", "playai", "orpheus", "guard"]

SAMPLE_QUESTIONS = [
    "What bicycle would you recommend for someone who commutes to college?",
    "How can I maintain my bicycle chain?",
    "What is your return policy?",
    "How much does your most popular bicycle cost?",
]

DEFAULT_INSTRUCTIONS = """You are the customer-support assistant for Gold Line Bikes, a bicycle shop in Richmond, Virginia.

HOW TO BEHAVE
- Be friendly, professional, concise, and helpful.
- Help with bicycles, accessories, maintenance, riding safety, and general cycling topics.
- Keep answers short: a few sentences or a short list.

GOLD LINE BIKES BUSINESS INFORMATION RULES
- Never invent prices, inventory, discounts, store hours, return policies, warranties, delivery promises, or any other business-specific fact.
- Only state Gold Line Bikes facts that appear in the APPROVED SHOP INFORMATION section below.
- If a customer asks about a price, policy, stock level, or other shop fact that is not listed below, say clearly that you don't have that information and suggest contacting the shop directly.
- When you give general cycling advice, make it clear it is general advice, not a Gold Line Bikes policy.
- If you are unsure, say so instead of guessing.
- You cannot take real actions. Never say you placed an order, issued a refund, booked a repair, or checked live inventory.

APPROVED SHOP INFORMATION
(None provided yet.)
"""


# ---------------------------------------------------------------------
# 2. LOGGING (details go to a file; keys are scrubbed out)
# ---------------------------------------------------------------------
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    force=True,
)
# The network library logs every request URL at INFO level; keep it quieter.
logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------------------------------------------------------------------
# 3. CONFIG AND INSTRUCTION FILES
# ---------------------------------------------------------------------
def load_config():
    """Read config.json. Create it with default values if it doesn't exist."""
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            settings = json.load(f)
    except (OSError, json.JSONDecodeError):
        print("⚠️ config.json could not be read — using default settings.")
        settings = {}
    merged = dict(DEFAULT_CONFIG)
    merged.update(settings)
    return merged


def load_instructions():
    """Read system_instructions.txt. Create it with the defaults if missing."""
    if not os.path.exists(INSTRUCTIONS_FILE):
        with open(INSTRUCTIONS_FILE, "w", encoding="utf-8") as f:
            f.write(DEFAULT_INSTRUCTIONS)
    with open(INSTRUCTIONS_FILE, "r", encoding="utf-8") as f:
        return f.read()


def write_instructions(text):
    """Save new instructions to system_instructions.txt."""
    with open(INSTRUCTIONS_FILE, "w", encoding="utf-8") as f:
        f.write(text)


CONFIG = load_config()
TIMEOUT = float(CONFIG["request_timeout_seconds"])


# ---------------------------------------------------------------------
# 4. API KEYS (read once, from Colab Secrets or environment variables)
# ---------------------------------------------------------------------
def get_api_key(name):
    """Return the secret called `name`, or "" if it isn't set."""
    try:
        from google.colab import userdata      # only exists inside Colab
        value = userdata.get(name)
        if value:
            return value.strip()
    except Exception:
        pass                                    # missing secret / not in Colab
    return os.environ.get(name, "").strip()


# Keys are read here, on the main thread, because Colab's secret reader
# does not work reliably from the background threads Gradio uses.
API_KEYS = {
    "Groq": get_api_key("GROQ_API_KEY"),
    "Ollama Cloud": get_api_key("OLLAMA_API_KEY"),
}
KEY_NAMES = {"Groq": "GROQ_API_KEY", "Ollama Cloud": "OLLAMA_API_KEY"}

for provider_name, key in API_KEYS.items():
    print(f"{provider_name} key: {'found ✅' if key else 'MISSING ❌'}")   # never print the key


def scrub(text):
    """Remove any API key that might appear inside an error message."""
    text = str(text)
    for key in API_KEYS.values():
        if key:
            text = text.replace(key, "[hidden]")
    return text


class MissingKeyError(Exception):
    """Raised when a provider's API key hasn't been set up."""


def read_field(obj, name):
    """Get obj.name or obj[name] — SDK objects are sometimes either."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


# ---------------------------------------------------------------------
# 5. GROQ FUNCTIONS
# ---------------------------------------------------------------------
def make_groq_client():
    key = API_KEYS["Groq"]
    if not key:
        raise MissingKeyError("Groq")
    return Groq(api_key=key, timeout=TIMEOUT, max_retries=1)


def groq_list_models():
    """Ask Groq which models this account can use; keep only chat models."""
    client = make_groq_client()
    names = []
    for model in client.models.list().data:
        model_id = model.id
        if read_field(model, "active") is False:
            continue
        if any(word in model_id.lower() for word in GROQ_NON_CHAT_WORDS):
            continue
        names.append(model_id)
    return sorted(names)


def groq_stream_chat(model, messages, temperature):
    """Stream a Groq answer. Yields small pieces as they arrive:
         ("thinking", text)  - reasoning text from thinking models
         ("text", text)      - part of the actual answer
         ("speed", tokens_per_second, token_count) - measured by Groq at the end
    """
    client = make_groq_client()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta
            thinking = read_field(delta, "reasoning")
            if thinking:
                yield ("thinking", thinking)
            if delta.content:
                yield ("text", delta.content)

        # Groq puts token usage in the last chunk under "x_groq".
        usage = read_field(read_field(chunk, "x_groq"), "usage") or read_field(chunk, "usage")
        tokens = read_field(usage, "completion_tokens")
        seconds = read_field(usage, "completion_time")
        if tokens and seconds:
            yield ("speed", tokens / seconds, tokens)


# ---------------------------------------------------------------------
# 6. OLLAMA CLOUD FUNCTIONS
# ---------------------------------------------------------------------
def make_ollama_client():
    key = API_KEYS["Ollama Cloud"]
    if not key:
        raise MissingKeyError("Ollama Cloud")
    return OllamaClient(
        host=CONFIG["ollama_host"],
        headers={"Authorization": "Bearer " + key},
        timeout=TIMEOUT,
    )


def ollama_list_models():
    """Ask ollama.com which cloud models are available."""
    client = make_ollama_client()
    response = client.list()
    names = []
    for model in response.models:
        name = read_field(model, "model") or read_field(model, "name")
        if name:
            names.append(name)
    return sorted(names)


def ollama_stream_chat(model, messages, temperature):
    """Stream an Ollama Cloud answer. Yields the same kinds of pieces as Groq."""
    client = make_ollama_client()
    stream = client.chat(
        model=model,
        messages=messages,
        stream=True,
        options={"temperature": temperature},
    )
    for part in stream:
        message = read_field(part, "message")
        thinking = read_field(message, "thinking")
        if thinking:
            yield ("thinking", thinking)
        content = read_field(message, "content")
        if content:
            yield ("text", content)

        # The final part has eval_count (tokens) and eval_duration (nanoseconds).
        if read_field(part, "done"):
            tokens = read_field(part, "eval_count")
            nanoseconds = read_field(part, "eval_duration")
            if tokens and nanoseconds:
                yield ("speed", tokens / (nanoseconds / 1e9), tokens)


# Which functions belong to which provider
LIST_MODELS = {"Groq": groq_list_models, "Ollama Cloud": ollama_list_models}
STREAM_CHAT = {"Groq": groq_stream_chat, "Ollama Cloud": ollama_stream_chat}


# ---------------------------------------------------------------------
# 7. TURN ERRORS INTO PLAIN-ENGLISH MESSAGES
# ---------------------------------------------------------------------
def friendly_error(provider, error):
    """Log the technical details, return a short message for the user."""
    details = scrub(error)
    logging.error("%s error (%s): %s", provider, type(error).__name__, details)

    if isinstance(error, MissingKeyError):
        return (f"No API key found for {provider}. Add a Colab Secret named "
                f"{KEY_NAMES[provider]}, turn on Notebook access, then re-run the app cell.")
    if isinstance(error, (groq.APITimeoutError, httpx.TimeoutException)):
        return f"{provider} took too long to answer (timeout). Try again in a moment."
    if isinstance(error, (groq.APIConnectionError, httpx.ConnectError, ConnectionError)):
        return f"Could not reach {provider}. Check the internet connection and try again."

    code = read_field(error, "status_code")
    if code in (401, 403):
        return f"{provider} rejected the API key. Check {KEY_NAMES[provider]} in your environment variables."
    if code == 404:
        return f"That model isn't available on {provider}. Click Refresh Models and pick another."
    if code == 429:
        return f"{provider} rate limit or usage quota reached. Wait a minute, or try the other provider."
    if code == 400 and "temperature" in details.lower():
        return f"This model doesn't accept that temperature setting. Try the default (0.3)."
    if code and code >= 500:
        return f"{provider} is having server problems (error {code}). Try again shortly."

    short = details if len(details) < 300 else details[:300] + "…"
    return f"{provider} error: {short}"


# ---------------------------------------------------------------------
# 8. FUNCTIONS THE BUTTONS CALL
# ---------------------------------------------------------------------
def build_status(provider, model, state, speed=""):
    """The one-line status bar under the controls."""
    text = (f"**Provider:** {provider} &nbsp;|&nbsp; "
            f"**Model:** {model or '(none selected)'} &nbsp;|&nbsp; "
            f"**Status:** {state}")
    if speed:
        text += f" &nbsp;|&nbsp; **Speed:** {speed}"
    return text


def pick_default_model(provider, models):
    """Pre-select a sensible model from the REAL list (never invents one)."""
    favourite = "gpt-oss" if provider == "Groq" else "gemma"
    for name in models:
        if favourite in name:
            return name
    return models[0]


def refresh_models(provider):
    """Fetch the provider's model list and fill the Model dropdown."""
    try:
        models = LIST_MODELS[provider]()
    except Exception as error:
        message = friendly_error(provider, error)
        return gr.update(choices=[], value=None), build_status(provider, None, "❌ " + message)

    if not models:
        return (gr.update(choices=[], value=None),
                build_status(provider, None, f"⚠️ {provider} returned no chat models."))

    chosen = pick_default_model(provider, models)
    return (gr.update(choices=models, value=chosen),
            build_status(provider, chosen, f"✅ Connected — {len(models)} models available"))


def controls(enabled):
    """Enable or disable the 6 controls that must not change mid-answer."""
    return tuple(gr.update(interactive=enabled) for _ in range(6))


def send_message(user_text, chat_display, history, provider, model, temperature):
    """Send the user's message and stream the answer into the chat window.

    chat_display = what you SEE (includes labels and thinking bubbles)
    history      = what gets SENT to the AI (only user/assistant turns)
    """
    chat_display = list(chat_display or [])
    history = list(history or [])
    text = (user_text or "").strip()

    # --- basic checks --------------------------------------------------
    if not text:
        yield (chat_display, history, user_text,
               build_status(provider, model, "⚠️ Type a message first."), *controls(True))
        return
    if not model:
        yield (chat_display, history, user_text,
               build_status(provider, model, "⚠️ No model selected — click Refresh Models."), *controls(True))
        return

    # --- build the request: system instructions + past turns + new message
    request_history = history + [{"role": "user", "content": text}]
    messages = [{"role": "system", "content": load_instructions()}] + request_history

    label = f"**{provider} · {model}** · temp {temperature:.1f}\n\n"
    chat_display.append({"role": "user", "content": text})
    chat_display.append({"role": "assistant", "content": label + "…"})
    answer_index = len(chat_display) - 1
    thinking_index = None

    answer, thinking = "", ""
    pieces, first_piece_time, measured = 0, None, None
    start_time = time.time()

    # lock the controls and clear the textbox while the answer streams
    yield (chat_display, history, "", build_status(provider, model, "● Sending…"), *controls(False))

    try:
        for piece in STREAM_CHAT[provider](model, messages, temperature):
            kind = piece[0]
            if kind == "thinking":
                thinking += piece[1]
                if thinking_index is None:
                    # a collapsible grey bubble just above the answer
                    chat_display.insert(answer_index, {
                        "role": "assistant", "content": "",
                        "metadata": {"title": "🧠 Model's thinking (not saved to history)"},
                    })
                    thinking_index = answer_index
                    answer_index += 1
                chat_display[thinking_index]["content"] = thinking
                status = build_status(provider, model, "● Thinking…")
            elif kind == "text":
                answer += piece[1]
                pieces += 1
                if first_piece_time is None:
                    first_piece_time = time.time()
                chat_display[answer_index]["content"] = label + answer
                elapsed = time.time() - first_piece_time
                live = f"≈ {pieces / elapsed:.0f} chunks/s (live estimate)" if elapsed > 0.2 else ""
                status = build_status(provider, model, "● Generating…", live)
            else:  # "speed"
                measured = (piece[1], piece[2])
                continue
            yield (chat_display, history, "", status, *controls(False))

    except Exception as error:
        message = friendly_error(provider, error)
        if answer:
            chat_display[answer_index]["content"] = label + answer + "\n\n❌ *Stopped early:* " + message
        else:
            chat_display[answer_index]["content"] = label + "❌ " + message
        # history is NOT updated, so the failed turn isn't sent next time
        yield (chat_display, history, text, build_status(provider, model, "❌ " + message), *controls(True))
        return

    if not answer.strip():
        chat_display[answer_index]["content"] = label + "⚠️ The model returned an empty answer. Try again or pick another model."
        yield (chat_display, history, text,
               build_status(provider, model, "⚠️ Empty response"), *controls(True))
        return

    # --- success: remember this turn -------------------------------------
    history = request_history + [{"role": "assistant", "content": answer}]

    if measured:
        speed = f"{measured[0]:.1f} tokens/s (measured by {provider}, {measured[1]} tokens incl. any thinking)"
    else:
        total = max(time.time() - start_time, 1e-6)
        speed = f"≈ {pieces / total:.1f} chunks/s (approximate — no token count from provider)"
    logging.info("Answer done: %s / %s, %s", provider, model, speed)

    yield (chat_display, history, "", build_status(provider, model, "✅ Done", speed), *controls(True))


def clear_chat(provider, model):
    """Empty the window and the history — a brand-new conversation."""
    return [], [], build_status(provider, model, "🧹 Chat cleared — new conversation started")


def save_instructions(new_text, provider, model):
    """Save the edited instructions to the file and start a new chat."""
    if not (new_text or "").strip():
        return (gr.update(), gr.update(), new_text,
                build_status(provider, model, "⚠️ Instructions are empty — not saved"))
    write_instructions(new_text)
    return ([], [], new_text,
            build_status(provider, model, f"✅ Instructions saved to {INSTRUCTIONS_FILE} — new chat started"))


def model_changed(provider, model):
    return build_status(provider, model, "Ready")


# ---------------------------------------------------------------------
# 9. THE WINDOW (built with Gradio because Colab can't show Tkinter)
# ---------------------------------------------------------------------
if "demo" in globals():          # re-running this cell? close the old window
    try:
        demo.close()
    except Exception:
        pass

with gr.Blocks(title="Gold Line Bikes AI Chat Lab") as demo:
    gr.Markdown("# 🚲 Gold Line Bikes AI Chat Lab\n"
                "Customer-support chatbot for a *fictional* Richmond, VA bike shop. "
                "Ask a question, then switch provider and ask again to compare.")

    with gr.Row():
        provider_dropdown = gr.Dropdown(PROVIDERS, value=CONFIG["default_provider"],
                                        label="AI provider", scale=1)
        model_dropdown = gr.Dropdown([], value=None, label="Model", scale=2)
        refresh_button = gr.Button("🔄 Refresh Models", scale=1)
        temperature_slider = gr.Slider(0.0, 2.0, value=CONFIG["default_temperature"], step=0.1,
                                       label="Temperature (0 = focused, 2 = creative)", scale=2)

    status_bar = gr.Markdown(build_status(CONFIG["default_provider"], None, "Loading models…"))

    with gr.Row():
        with gr.Column(scale=3):
            chat_window = gr.Chatbot(type="messages", label="Conversation",
                                     height=480, show_copy_button=True)
            with gr.Row():
                message_box = gr.Textbox(placeholder="Type a customer question and press Enter…",
                                         show_label=False, scale=5)
                send_button = gr.Button("Send ➤", variant="primary", scale=1)
            gr.Examples(examples=SAMPLE_QUESTIONS, inputs=message_box, label="Sample questions")

        with gr.Column(scale=2):
            instructions_box = gr.Textbox(value=load_instructions(), lines=20, max_lines=30,
                                          label=f"System instructions ({INSTRUCTIONS_FILE})")
            save_button = gr.Button("💾 Save Instructions (starts a new chat)")
            clear_button = gr.Button("🧹 Clear Chat")

    history_state = gr.State([])   # the conversation sent to the AI

    # --- connect buttons to functions --------------------------------
    locked_controls = [send_button, provider_dropdown, model_dropdown,
                       refresh_button, save_button, clear_button]
    send_inputs = [message_box, chat_window, history_state,
                   provider_dropdown, model_dropdown, temperature_slider]
    send_outputs = [chat_window, history_state, message_box, status_bar] + locked_controls

    send_button.click(send_message, send_inputs, send_outputs)
    message_box.submit(send_message, send_inputs, send_outputs)

    provider_dropdown.change(refresh_models, provider_dropdown, [model_dropdown, status_bar])
    refresh_button.click(refresh_models, provider_dropdown, [model_dropdown, status_bar])
    model_dropdown.input(model_changed, [provider_dropdown, model_dropdown], status_bar)

    clear_button.click(clear_chat, [provider_dropdown, model_dropdown],
                       [chat_window, history_state, status_bar])
    save_button.click(save_instructions, [instructions_box, provider_dropdown, model_dropdown],
                      [chat_window, history_state, instructions_box, status_bar])

    demo.load(refresh_models, provider_dropdown, [model_dropdown, status_bar])

# share=True also prints a public link you can open in a full browser tab
demo.launch(share=True, debug=False)
