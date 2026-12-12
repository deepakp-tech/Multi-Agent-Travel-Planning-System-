// Old "travel_thread_id" values are simply ignored after the rename.
const THREAD_KEY = "sahayatri_thread_id";
let currentThreadId = localStorage.getItem(THREAD_KEY) || null;
let latestAnswerMarkdown = "";
// What the current thread is waiting for: null, "clarification" or "approval".
let waitingFor = null;
let pendingQuestions = [];

const AGENT_LABELS = {
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  experiences_agent: "🎯 Experiences Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};

// Server errors carry a generic message plus a request ID that matches the server log.
function withRequestId(data, fallback) {
  const message = data.error || fallback;
  return data.request_id ? `${message} (request ID: ${data.request_id})` : message;
}

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");

  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;
  document.getElementById("continueBtn").disabled = isLoading;
  document.getElementById("useSuggestionsBtn").disabled = isLoading;

  if (isLoading && mode === "draft") {
    btnText.classList.add("hidden");
    btnLoader.classList.remove("hidden");
  } else {
    btnText.classList.remove("hidden");
    btnLoader.classList.add("hidden");
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  if (typeof marked !== "undefined") {
    element.innerHTML = marked.parse(markdown || "");
  } else {
    element.innerText = markdown || "";
  }
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");

  reasoning.textContent = data.supervisor_reasoning || "Supervisor routing completed.";
  chips.innerHTML = "";

  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("span");
    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;
    chips.appendChild(chip);
  });

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false) {
  latestAnswerMarkdown = answer || "";

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultTitle = document.getElementById("resultTitle");

  renderMarkdown(resultBox, latestAnswerMarkdown);
  threadInfo.textContent = `Thread ID: ${threadId}`;
  resultTitle.textContent = isDraft ? "Draft Travel Plan" : "Your Final AI Travel Plan";
  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function showApproval(data) {
  waitingFor = "approval";
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  const revision = data.revision ? `Revision ${data.revision}. ` : "";
  approvalRequest.textContent = revision + (data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.");
  section.classList.remove("hidden");
}

function hideApproval() {
  if (waitingFor === "approval") waitingFor = null;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function sendMessage() {
  hideError();

  if (waitingFor) {
    showError(waitingFor === "clarification"
      ? "Please answer the questions (or use the suggestions) before starting another plan."
      : "Please approve or revise the current draft before starting another plan.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  setLoading(true, "draft");

  try {
    const response = await fetch("/api/travel", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      // Each new plan starts a fresh server-side thread; thread_id is only sent to /approve.
      body: JSON.stringify({
        message: message
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(withRequestId(data, "Something went wrong."));
    }

    handleResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "draft");
  }
}

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || waitingFor !== "approval") {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError("Please enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/resume", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        thread_id: currentThreadId,
        type: "approval",
        payload: { approved: approved, feedback: feedback }
      })
    });

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(withRequestId(data, "Could not resume the travel workflow."));
    }

    feedbackInput.value = "";
    handleResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const resultBox = document.getElementById("resultBox");
  const text = resultBox.innerText;

  if (!text) {
    return;
  }

  navigator.clipboard.writeText(text)
    .then(() => {
      const copyBtn = document.querySelector(".copy-btn");
      const oldText = copyBtn.textContent;
      copyBtn.textContent = "Copied!";

      setTimeout(() => {
        copyBtn.textContent = oldText;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");
  const oldText = downloadBtn.textContent;
  downloadBtn.textContent = "Preparing PDF...";
  downloadBtn.disabled = true;

  const options = {
    margin: 0.5,
    filename: "sahayatri-plan.pdf",
    image: {
      type: "jpeg",
      quality: 0.98
    },
    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff"
    },
    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },
    pagebreak: {
      mode: ["avoid-all", "css", "legacy"]
    }
  };

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()
    .then(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
    })
    .catch(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
      showError("Could not download PDF.");
    });
}

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    sendMessage();
  }
});

// --- responses and clarifying questions (Step 7b) -----------------------------------

function handleResponse(data) {
  currentThreadId = data.thread_id;
  localStorage.setItem(THREAD_KEY, currentThreadId);
  const pending = data.requires_input ? data.requires_input.type : null;

  if (pending === "clarification") {
    hideApproval();
    showClarification(data.requires_input.questions || []);
    return;
  }
  hideClarification();
  showWorkflow(data);
  if (pending === "approval") {
    // A first draft, or a revised draft after "request changes".
    showResult(data.itinerary || data.answer, data.thread_id, true);
    showApproval(data);
  } else {
    hideApproval();
    showResult(data.answer, data.thread_id, false);
  }
}

// All text from the server (questions, options, suggestions) is set with textContent,
// never innerHTML: it is model output and must not be able to inject markup.
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function chipGroup(options, selected, multiple) {
  const row = el("div", "question-row");
  options.forEach((option) => {
    const chip = el("button", "chip", option);
    chip.type = "button";
    chip.dataset.value = option;
    if (selected.includes(option)) chip.classList.add("selected");
    chip.onclick = () => {
      if (!multiple) row.querySelectorAll(".chip").forEach((c) => c.classList.remove("selected"));
      chip.classList.toggle("selected", multiple ? !chip.classList.contains("selected") : true);
    };
    row.appendChild(chip);
  });
  return row;
}

function suggestionText(q) {
  const s = q.suggested_answer;
  if (s === null || s === undefined) return "";
  if (q.kind === "money") {
    return `${s.currency} ${Number(s.amount).toLocaleString()} ${s.scope === "per_person" ? "per person" : "total"}`;
  }
  return Array.isArray(s) ? s.join(", ") : String(s);
}

function renderQuestion(q) {
  const box = el("div", "question");
  box.dataset.id = q.id;
  box.appendChild(el("label", "question-label", q.question + (q.required ? " *" : "")));
  const s = q.suggested_answer;

  if (q.kind === "choice" || q.kind === "multi_choice") {
    const multiple = q.kind === "multi_choice";
    const chosen = s === null || s === undefined ? [] : (Array.isArray(s) ? s : [String(s)]);
    box.appendChild(chipGroup(q.options, chosen, multiple));
    if (q.allow_other) {
      const other = el("input", "other-input");
      other.type = "text";
      other.maxLength = 200;
      other.placeholder = multiple ? "Other (comma-separated)" : "Or type your own";
      const extra = chosen.filter((v) => !q.options.includes(v));
      other.value = extra.join(", ");
      box.appendChild(other);
    }
  } else if (q.kind === "money") {
    const row = el("div", "question-row");
    const amount = el("input", "money-amount");
    amount.type = "number";
    amount.min = "1";
    amount.placeholder = "Amount";
    const currency = el("select", "money-currency");
    const codes = ["INR", "USD", "EUR", "GBP"];
    if (s && !codes.includes(s.currency)) codes.unshift(s.currency);
    codes.forEach((code) => currency.appendChild(el("option", "", code)));
    if (s) {
      amount.value = s.amount;
      currency.value = s.currency;
    }
    row.appendChild(amount);
    row.appendChild(currency);
    box.appendChild(row);
    const scope = chipGroup(["total", "per person"], [s && s.scope === "per_person" ? "per person" : "total"], false);
    scope.classList.add("money-scope");
    box.appendChild(scope);
  } else if (q.kind === "date") {
    const row = el("div", "question-row");
    const month = el("input", "date-month");
    month.type = "month";
    const day = el("input", "date-day");
    day.type = "date";
    day.title = "Exact start date (optional)";
    if (typeof s === "string") (s.length === 7 ? month : day).value = s;
    row.appendChild(month);
    row.appendChild(el("span", "question-hint", "or exact date"));
    row.appendChild(day);
    box.appendChild(row);
  } else {
    const input = el("input", "plain-input");
    input.type = q.kind === "number" ? "number" : "text";
    if (q.kind === "number") input.min = "1";
    input.maxLength = 200;
    if (s !== null && s !== undefined) input.value = s;
    if (q.field === "origin") input.placeholder = "e.g. your home city";
    box.appendChild(input);
  }

  const hint = suggestionText(q);
  if (hint) {
    box.appendChild(el("div", "question-hint", `Suggested: ${hint}${q.reason_for_suggestion ? " — " + q.reason_for_suggestion : ""}`));
  }
  box.appendChild(el("div", "question-error hidden"));
  return box;
}

function showClarification(questions) {
  waitingFor = "clarification";
  pendingQuestions = questions;
  const form = document.getElementById("clarifyForm");
  form.replaceChildren(...questions.map(renderQuestion));
  const section = document.getElementById("clarifySection");
  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function hideClarification() {
  if (waitingFor === "clarification") waitingFor = null;
  document.getElementById("clarifySection").classList.add("hidden");
}

function readAnswer(q, box) {
  const selected = [...box.querySelectorAll(".question-row:not(.money-scope) .chip.selected")]
    .map((c) => c.dataset.value);
  if (q.kind === "choice" || q.kind === "multi_choice") {
    const other = box.querySelector(".other-input");
    const extra = other && other.value.trim()
      ? (q.kind === "multi_choice" ? other.value.split(",").map((v) => v.trim()).filter(Boolean) : [other.value.trim()])
      : [];
    if (q.kind === "choice") return extra[0] || selected[0] || null;
    const all = [...selected, ...extra];
    return all.length ? all : null;
  }
  if (q.kind === "money") {
    const amount = box.querySelector(".money-amount").value;
    if (!amount) return null;
    const scope = box.querySelector(".money-scope .chip.selected");
    return {
      amount: Number(amount),
      currency: box.querySelector(".money-currency").value,
      scope: scope && scope.dataset.value === "per person" ? "per_person" : "total"
    };
  }
  if (q.kind === "date") {
    return box.querySelector(".date-day").value || box.querySelector(".date-month").value || null;
  }
  const value = box.querySelector(".plain-input").value.trim();
  return value || null;
}

function showFieldErrors(errors) {
  document.querySelectorAll("#clarifyForm .question").forEach((box) => {
    const target = box.querySelector(".question-error");
    const message = errors[box.dataset.id];
    target.textContent = message || "";
    target.classList.toggle("hidden", !message);
  });
}

async function submitClarification(useSuggestions) {
  hideError();
  if (!currentThreadId || waitingFor !== "clarification") {
    showError("There are no questions waiting for answers.");
    return;
  }
  const answers = {};
  if (!useSuggestions) {
    document.querySelectorAll("#clarifyForm .question").forEach((box) => {
      const q = pendingQuestions.find((item) => item.id === box.dataset.id);
      const value = q ? readAnswer(q, box) : null;
      if (value !== null) answers[q.id] = value;
    });
  }
  showFieldErrors({});
  setLoading(true, "approval");
  try {
    const response = await fetch("/api/travel/resume", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: currentThreadId,
        type: "clarification",
        payload: { answers: answers, use_suggestions: useSuggestions }
      })
    });
    const data = await response.json();
    if (response.status === 422 && data.field_errors) {
      showFieldErrors(data.field_errors);
      throw new Error(data.error);
    }
    if (!response.ok || !data.success) {
      throw new Error(withRequestId(data, "Could not continue planning."));
    }
    handleResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "approval");
  }
}
