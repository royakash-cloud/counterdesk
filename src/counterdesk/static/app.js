// CounterDesk chat page. Text from the server is only ever set with textContent, never as HTML.
const form = document.getElementById("ask-form");
const box = document.getElementById("question");
const send = document.getElementById("send");
const log = document.getElementById("log");
const count = document.getElementById("count");
const HANDOVER = "HAND OVER TO THE SENIOR PHARMACIST";

function sessionId() {  // one conversation per browser tab, so follow-up questions keep context
  let id = null;
  try { id = sessionStorage.getItem("counterdesk-session"); } catch (e) { /* storage blocked */ }
  if (!id) {
    id = crypto.randomUUID();
    try { sessionStorage.setItem("counterdesk-session", id); } catch (e) { /* keep in memory */ }
  }
  return id;
}
const SESSION = sessionId();

function bubble(cls, text) {
  const el = document.createElement("div");
  el.className = "msg " + cls;
  if (text) el.textContent = text;
  log.appendChild(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function showReply(el, result) {
  el.textContent = "";
  const [answerPart, handoverPart] = result.reply.split(HANDOVER);
  const lines = answerPart.trim().split("\n");
  const sources = lines.length > 1 && lines[lines.length - 1].startsWith("Sources:") ? lines.pop() : null;
  const main = document.createElement("div");
  main.textContent = lines.join("\n");
  el.appendChild(main);
  if (sources) {
    const s = document.createElement("div");
    s.className = "sources";
    s.textContent = sources;
    el.appendChild(s);
  }
  if (handoverPart !== undefined) {
    const h = document.createElement("div");
    h.className = "handover";
    h.textContent = HANDOVER + handoverPart;
    el.appendChild(h);
  }
}

async function ask(question) {
  bubble("user", question);
  const el = bubble("bot");
  const steps = document.createElement("div");
  steps.className = "steps";
  steps.textContent = "Sending...";
  el.appendChild(steps);
  send.disabled = true;
  try {
    const res = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: SESSION }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      const detail = typeof data.detail === "string" ? data.detail
        : res.status === 422 ? "Please type a question of up to 500 characters." : "Something went wrong.";
      el.classList.add("error");
      el.textContent = detail;
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const type = (raw.match(/^event: (.*)$/m) || [])[1];
        const data = JSON.parse((raw.match(/^data: (.*)$/m) || [])[1] || "{}");
        if (type === "step") steps.textContent = data.label + "...";
        else if (type === "final") showReply(el, data);
        else if (type === "error") { el.classList.add("error"); el.textContent = data.error; }
      }
    }
  } catch (e) {
    el.classList.add("error");
    el.textContent = "Could not reach CounterDesk. If the demo was asleep, wait a minute and try again.";
  } finally {
    send.disabled = false;
    box.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = box.value.trim();
  if (!q || send.disabled) return;
  box.value = "";
  count.textContent = "0 / 500";
  ask(q);
});
box.addEventListener("input", () => { count.textContent = box.value.length + " / 500"; });
box.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
document.querySelectorAll(".example").forEach((b) => b.addEventListener("click", () => {
  if (!send.disabled) ask(b.textContent);
}));