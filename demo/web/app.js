const state = {
  sessionId: null,
  streaming: false,
  abortController: null,
  hasMessages: false,
  stickToBottom: true,
  suggestionKind: "curated",
  config: null,
  settings: {
    mode: "auto",
    rag_style: "natural",
    retrieval_mode: "hybrid",
    rerank: false,
  },
  curatedSuggestions: [],
  evalSuggestions: [],
  evalTotal: 0,
};

const els = {
  topbar: document.getElementById("topbar"),
  brandTitle: document.getElementById("brand-title"),
  brandModel: document.getElementById("brand-model"),
  newChatBtn: document.getElementById("new-chat-btn"),
  settingsBtn: document.getElementById("settings-btn"),
  settingsPopover: document.getElementById("settings-popover"),
  segMode: document.getElementById("seg-mode"),
  segStyle: document.getElementById("seg-style"),
  segRetrieval: document.getElementById("seg-retrieval"),
  rerankToggle: document.getElementById("rerank-toggle"),
  rerankModelLabel: document.getElementById("rerank-model-label"),
  settingsMeta: document.getElementById("settings-meta"),
  threadScroll: document.getElementById("thread-scroll"),
  messages: document.getElementById("messages"),
  composerForm: document.getElementById("composer-form"),
  promptInput: document.getElementById("prompt-input"),
  quickMode: document.getElementById("quick-mode"),
  activeFlags: document.getElementById("active-flags"),
  sendBtn: document.getElementById("send-btn"),
  iconSend: document.querySelector("#send-btn .icon-send"),
  iconStop: document.querySelector("#send-btn .icon-stop"),
  suggestionsStage: document.getElementById("suggestions-stage"),
  suggestionsBar: document.getElementById("suggestions-bar"),
  suggestionTabs: document.getElementById("suggestion-tabs"),
  evalTabBtn: document.getElementById("eval-tab-btn"),
  shuffleBtn: document.getElementById("shuffle-btn"),
  suggestionsGrid: document.getElementById("suggestions-grid"),
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function safeUrl(raw) {
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

function formatInline(text, enableCitations) {
  const placeholders = [];
  let escaped = escapeHtml(text);

  // Preserve inline code first so formatting inside code stays literal.
  escaped = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const token = `\u0000CODE${placeholders.length}\u0000`;
    placeholders.push(`<code>${code}</code>`);
    return token;
  });

  // Markdown links [label](https://...)
  escaped = escaped.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
    const clean = safeUrl(url);
    if (!clean) return label;
    const token = `\u0000LINK${placeholders.length}\u0000`;
    placeholders.push(
      `<a href="${escapeHtml(clean)}" target="_blank" rel="noopener noreferrer">${label}</a>`
    );
    return token;
  });

  // Bold and italic
  escaped = escaped.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  escaped = escaped.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s.,!?;:)]|$)/g, "$1<em>$2</em>");

  if (enableCitations) {
    escaped = escaped.replace(/\[(S[1-9][0-9]*)\]/g, (_, sid) => {
      return `<button type="button" class="cite-ref" data-cite="${sid}" aria-label="Show source ${sid}">${sid}</button>`;
    });
  }

  for (let i = 0; i < placeholders.length; i += 1) {
    const htmlChunk = placeholders[i];
    escaped = escaped.replace(`\u0000CODE${i}\u0000`, () => htmlChunk);
    escaped = escaped.replace(`\u0000LINK${i}\u0000`, () => htmlChunk);
  }
  return escaped;
}

function renderMarkdown(markdown, { enableCitations = false } = {}) {
  const normalized = String(markdown || "").replace(/\r\n?/g, "\n");
  const blocks = [];
  const codeFenceRe = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;

  while ((match = codeFenceRe.exec(normalized)) !== null) {
    if (match.index > lastIndex) {
      blocks.push({ type: "text", value: normalized.slice(lastIndex, match.index) });
    }
    blocks.push({ type: "code", lang: match[1] || "", value: match[2] });
    lastIndex = codeFenceRe.lastIndex;
  }
  if (lastIndex < normalized.length) {
    blocks.push({ type: "text", value: normalized.slice(lastIndex) });
  }

  const htmlParts = [];
  for (const block of blocks) {
    if (block.type === "code") {
      const codeHtml = escapeHtml(block.value.replace(/\n$/, ""));
      htmlParts.push(
        `<pre><button type="button" class="code-copy-btn">Copy</button><code>${codeHtml}</code></pre>`
      );
      continue;
    }

    const lines = block.value.split("\n");
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i += 1;
        continue;
      }

      const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
      if (headingMatch) {
        htmlParts.push(`<h3>${formatInline(headingMatch[1].trim(), enableCitations)}</h3>`);
        i += 1;
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(
            `<li>${formatInline(lines[i].replace(/^\s*[-*]\s+/, ""), enableCitations)}</li>`
          );
          i += 1;
        }
        htmlParts.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          items.push(
            `<li>${formatInline(lines[i].replace(/^\s*\d+\.\s+/, ""), enableCitations)}</li>`
          );
          i += 1;
        }
        htmlParts.push(`<ol>${items.join("")}</ol>`);
        continue;
      }

      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^#{1,4}\s+/.test(lines[i]) &&
        !/^\s*[-*]\s+/.test(lines[i]) &&
        !/^\s*\d+\.\s+/.test(lines[i])
      ) {
        paraLines.push(lines[i]);
        i += 1;
      }
      htmlParts.push(`<p>${formatInline(paraLines.join(" "), enableCitations)}</p>`);
    }
  }

  return htmlParts.join("");
}

function setLayoutMode(hasMessages) {
  state.hasMessages = hasMessages;
  document.body.classList.toggle("state-chat", hasMessages);
  document.body.classList.toggle("state-empty", !hasMessages);
  els.newChatBtn.classList.toggle("hidden", !hasMessages);
  if (!hasMessages) {
    els.topbar.classList.remove("is-scrolled");
  }
}

function syncSendButton() {
  const hasText = els.promptInput.value.trim().length > 0;
  els.sendBtn.classList.toggle("is-streaming", state.streaming);
  els.iconSend.classList.toggle("hidden", state.streaming);
  els.iconStop.classList.toggle("hidden", !state.streaming);
  els.sendBtn.disabled = !state.streaming && !hasText;
  els.sendBtn.setAttribute("aria-label", state.streaming ? "Stop generating" : "Send message");
}

function autoResizeInput() {
  els.promptInput.style.height = "auto";
  const nextHeight = Math.min(els.promptInput.scrollHeight, 180);
  els.promptInput.style.height = `${nextHeight}px`;
}

function updateActiveFlags() {
  const flags = [];
  if (state.settings.rag_style === "terse") {
    flags.push("Terse");
  }
  if (state.config && state.settings.retrieval_mode !== state.config.defaults.retrieval_mode) {
    flags.push(state.settings.retrieval_mode.toUpperCase() === "BM25"
      ? "BM25"
      : state.settings.retrieval_mode[0].toUpperCase() + state.settings.retrieval_mode.slice(1));
  }
  if (state.settings.rerank) {
    flags.push("Rerank on");
  }
  els.activeFlags.textContent = flags.join(" · ");
}

function renderSegmented(container, options, currentValue, onChange) {
  container.innerHTML = "";
  for (const option of options) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "seg-option";
    button.setAttribute("role", "radio");
    const active = option.value === currentValue;
    button.setAttribute("aria-checked", String(active));
    if (active) button.classList.add("active");
    button.textContent = option.label;
    button.addEventListener("click", () => {
      onChange(option.value);
      syncSettingsUI();
    });
    container.appendChild(button);
  }
}

function syncSettingsUI() {
  if (!state.config) return;
  renderSegmented(els.segMode, state.config.options.modes, state.settings.mode, (value) => {
    state.settings.mode = value;
  });
  renderSegmented(
    els.segStyle,
    state.config.options.rag_styles,
    state.settings.rag_style,
    (value) => {
      state.settings.rag_style = value;
    }
  );
  renderSegmented(
    els.segRetrieval,
    state.config.options.retrieval_modes,
    state.settings.retrieval_mode,
    (value) => {
      state.settings.retrieval_mode = value;
    }
  );
  els.quickMode.value = state.settings.mode;
  els.rerankToggle.setAttribute("aria-checked", String(Boolean(state.settings.rerank)));
  updateActiveFlags();
}

function renderSuggestions() {
  const items =
    state.suggestionKind === "eval" ? state.evalSuggestions : state.curatedSuggestions;
  const hasEval = state.evalTotal > 0;
  els.suggestionsBar.classList.toggle("hidden", !hasEval);
  els.evalTabBtn.classList.toggle("hidden", !hasEval);
  els.shuffleBtn.classList.toggle("hidden", !(hasEval && state.suggestionKind === "eval"));

  for (const tab of els.suggestionTabs.querySelectorAll("[role='tab']")) {
    const isActive = tab.dataset.kind === state.suggestionKind;
    tab.classList.toggle("active", isActive);
    tab.setAttribute("aria-selected", String(isActive));
  }

  els.suggestionsGrid.innerHTML = "";
  for (const item of items) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "suggestion-item";

    const text = document.createElement("span");
    text.className = "suggestion-text";
    text.textContent = item.question;
    button.appendChild(text);

    if (item.category) {
      const meta = document.createElement("span");
      meta.className = "suggestion-meta";
      meta.textContent = item.category;
      button.appendChild(meta);
    }

    button.addEventListener("click", () => {
      sendPrompt(item.question);
    });
    els.suggestionsGrid.appendChild(button);
  }
}

async function shuffleEvalQuestions() {
  try {
    const res = await fetch("/api/suggestions?kind=eval&count=4");
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.items) && data.items.length > 0) {
      state.evalSuggestions = data.items;
      renderSuggestions();
    }
  } catch {
    // Keep existing suggestions if offline.
  }
}

function isNearBottom() {
  const el = els.threadScroll;
  return el.scrollHeight - el.scrollTop - el.clientHeight < 110;
}

function scrollToBottom(force = false) {
  if (force || state.stickToBottom) {
    els.threadScroll.scrollTop = els.threadScroll.scrollHeight;
  }
}

function buildSourcesElement(sources) {
  const container = document.createElement("div");
  container.className = "turn-sources hidden";

  for (const source of sources) {
    const item = document.createElement("article");
    item.className = source.cited ? "source-item is-cited" : "source-item";
    item.dataset.sourceId = source.id;

    const head = document.createElement("div");
    head.className = "source-head";

    const titleRow = document.createElement("div");
    titleRow.className = "source-title-row";

    const idSpan = document.createElement("span");
    idSpan.className = "source-id";
    idSpan.textContent = source.cited ? `${source.id} · Cited` : source.id;
    titleRow.appendChild(idSpan);

    const linkUrl = safeUrl(source.url);
    if (linkUrl) {
      const link = document.createElement("a");
      link.className = "source-title";
      link.href = linkUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = source.title;
      titleRow.appendChild(link);
    } else {
      const titleSpan = document.createElement("span");
      titleSpan.className = "source-title";
      titleSpan.textContent = source.title;
      titleRow.appendChild(titleSpan);
    }

    head.appendChild(titleRow);

    if (source.score !== null && source.score !== undefined) {
      const scoreSpan = document.createElement("span");
      scoreSpan.className = "source-score";
      scoreSpan.textContent = Number(source.score).toFixed(3);
      head.appendChild(scoreSpan);
    }

    item.appendChild(head);

    if (source.snippet) {
      const snippet = document.createElement("p");
      snippet.className = "source-snippet";
      snippet.textContent = source.snippet;
      item.appendChild(snippet);
    }

    container.appendChild(item);
  }

  return container;
}

function buildTurnFooter(payload, sourcesEl, copyText) {
  const footer = document.createElement("div");
  footer.className = "turn-footer";

  const hasSources = payload.route === "rag" && Array.isArray(payload.sources) && payload.sources.length > 0;
  let sourcesToggle = null;

  if (hasSources && sourcesEl) {
    const count = payload.sources.length;
    const citedCount = Array.isArray(payload.cited_ids) ? payload.cited_ids.length : 0;
    const labelParts = [`${count} ${count === 1 ? "source" : "sources"}`];
    if (citedCount > 0) {
      labelParts.push(`${citedCount} cited`);
    } else if (payload.abstained) {
      labelParts.push("no supported answer");
    }

    sourcesToggle = document.createElement("button");
    sourcesToggle.type = "button";
    sourcesToggle.className = "meta-action has-accent";
    sourcesToggle.setAttribute("aria-expanded", "false");
    sourcesToggle.innerHTML =
      `<span>${escapeHtml(labelParts.join(" · "))}</span>` +
      `<svg class="meta-chevron" width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">` +
      `<path d="M3.5 5.25L7 8.75L10.5 5.25" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>` +
      `</svg>`;
    sourcesToggle.addEventListener("click", () => {
      const expanded = sourcesToggle.getAttribute("aria-expanded") === "true";
      sourcesToggle.setAttribute("aria-expanded", String(!expanded));
      sourcesEl.classList.toggle("hidden", expanded);
    });
    footer.appendChild(sourcesToggle);
  } else {
    const routeLabel = document.createElement("span");
    routeLabel.textContent =
      payload.route === "rag" ? "Next Lab RAG · no sources" : "General chat";
    footer.appendChild(routeLabel);
  }

  if (typeof payload.elapsed_seconds === "number" && payload.elapsed_seconds > 0) {
    const timing = document.createElement("span");
    timing.textContent = `${payload.elapsed_seconds.toFixed(1)}s`;
    footer.appendChild(timing);
  }

  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "meta-action";
  copyBtn.textContent = "Copy";
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(copyText);
      copyBtn.textContent = "Copied";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1500);
    } catch {
      copyBtn.textContent = "Copy";
    }
  });
  footer.appendChild(copyBtn);

  return { footer, sourcesToggle };
}

function wireCodeCopyButtons(container) {
  for (const btn of container.querySelectorAll(".code-copy-btn")) {
    btn.addEventListener("click", async () => {
      const code = btn.parentElement?.querySelector("code")?.textContent || "";
      try {
        await navigator.clipboard.writeText(code);
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = "Copy";
        }, 1500);
      } catch {
        btn.textContent = "Copy";
      }
    });
  }
}

function wireCitationClicks(container, sourcesEl, sourcesToggle) {
  if (!sourcesEl || !sourcesToggle) return;
  for (const btn of container.querySelectorAll(".cite-ref")) {
    btn.addEventListener("click", () => {
      const sid = btn.dataset.cite;
      sourcesToggle.setAttribute("aria-expanded", "true");
      sourcesEl.classList.remove("hidden");
      const target = sourcesEl.querySelector(`[data-source-id="${CSS.escape(sid)}"]`);
      if (target) {
        for (const item of sourcesEl.querySelectorAll(".source-item.is-highlighted")) {
          item.classList.remove("is-highlighted");
        }
        target.classList.add("is-highlighted");
        target.scrollIntoView({ behavior: "smooth", block: "nearest" });
        setTimeout(() => target.classList.remove("is-highlighted"), 2200);
      }
    });
  }
}

function appendUserTurn(text) {
  const row = document.createElement("div");
  row.className = "turn-user";
  const bubble = document.createElement("div");
  bubble.className = "user-bubble";
  bubble.textContent = text;
  row.appendChild(bubble);
  els.messages.appendChild(row);
}

function appendAssistantTurn() {
  const turn = document.createElement("article");
  turn.className = "turn-assistant";
  const body = document.createElement("div");
  body.className = "assistant-body";
  body.innerHTML =
    `<div class="thinking-line" role="status">` +
    `<span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span>` +
    `<span>Thinking</span></div>`;
  turn.appendChild(body);
  els.messages.appendChild(turn);
  return { turn, body };
}

async function consumeSSE(response, handlers) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processBlock = (rawBlock) => {
    let eventName = "message";
    const dataLines = [];
    for (const line of rawBlock.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    let parsed;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    handlers[eventName]?.(parsed);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let splitAt;
    while ((splitAt = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, splitAt);
      buffer = buffer.slice(splitAt + 2);
      if (block.trim()) processBlock(block);
    }
  }
  if (buffer.trim()) {
    processBlock(buffer);
  }
}

async function sendPrompt(rawText) {
  const text = (rawText ?? els.promptInput.value).trim();
  if (!text || state.streaming) return;

  setLayoutMode(true);
  closeSettings();
  els.promptInput.value = "";
  autoResizeInput();

  state.stickToBottom = true;
  appendUserTurn(text);
  const { turn, body } = appendAssistantTurn();
  scrollToBottom(true);

  const controller = new AbortController();
  state.streaming = true;
  state.abortController = controller;
  syncSendButton();

  let streamedText = "";
  let rafId = null;
  let completedPayload = null;
  let errorMessage = null;

  const cancelPendingRender = () => {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  };

  const flushStreamRender = () => {
    rafId = null;
    body.innerHTML = renderMarkdown(streamedText, { enableCitations: false });
    scrollToBottom(false);
  };

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        message: text,
        mode: state.settings.mode,
        rag_style: state.settings.rag_style,
        retrieval_mode: state.settings.retrieval_mode,
        rerank: state.settings.rerank,
      }),
      signal: controller.signal,
    });

    if (!res.ok) {
      let detail = "Could not send message.";
      try {
        const err = await res.json();
        if (err && err.error) detail = err.error;
      } catch {
        // Ignore JSON parse errors on error responses.
      }
      throw new Error(detail);
    }

    await consumeSSE(res, {
      start: (data) => {
        if (data.session_id) state.sessionId = data.session_id;
      },
      delta: (data) => {
        if (!data.text) return;
        streamedText += data.text;
        if (rafId === null) {
          rafId = requestAnimationFrame(flushStreamRender);
        }
      },
      done: (data) => {
        if (data.session_id) state.sessionId = data.session_id;
        completedPayload = data;
      },
      error: (data) => {
        errorMessage = data.message || "The assistant could not answer.";
      },
    });
  } catch (err) {
    cancelPendingRender();
    if (err?.name === "AbortError") {
      if (!streamedText) {
        body.innerHTML = `<p class="turn-error">Response stopped.</p>`;
      } else {
        body.innerHTML = renderMarkdown(streamedText, { enableCitations: false });
        wireCodeCopyButtons(body);
      }
      return;
    }
    errorMessage = err?.message || "Connection to the demo server failed.";
  } finally {
    cancelPendingRender();
    state.streaming = false;
    state.abortController = null;
    syncSendButton();
  }

  if (errorMessage) {
    body.innerHTML = `<p class="turn-error">${escapeHtml(errorMessage)}</p>`;
    scrollToBottom(false);
    return;
  }

  if (completedPayload) {
    const finalText = completedPayload.text || streamedText || "I could not produce an answer for that turn.";
    const isRag = completedPayload.route === "rag";
    body.innerHTML = renderMarkdown(finalText, { enableCitations: isRag });
    wireCodeCopyButtons(body);

    const hasSources = isRag && Array.isArray(completedPayload.sources) && completedPayload.sources.length > 0;
    const sourcesEl = hasSources ? buildSourcesElement(completedPayload.sources) : null;
    const { footer, sourcesToggle } = buildTurnFooter(completedPayload, sourcesEl, finalText);

    turn.appendChild(footer);
    if (sourcesEl) {
      turn.appendChild(sourcesEl);
      wireCitationClicks(body, sourcesEl, sourcesToggle);
    }
    scrollToBottom(false);
  }
}

async function startNewChat() {
  if (state.streaming && state.abortController) {
    state.abortController.abort();
  }
  const previousId = state.sessionId;
  state.sessionId = null;
  els.messages.innerHTML = "";
  setLayoutMode(false);
  els.promptInput.focus();

  if (previousId) {
    try {
      await fetch("/api/sessions/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: previousId }),
      });
    } catch {
      // Ignore reset network errors.
    }
  }
}

function toggleSettings(forceOpen) {
  const isOpen = !els.settingsPopover.classList.contains("hidden");
  const nextOpen = typeof forceOpen === "boolean" ? forceOpen : !isOpen;
  els.settingsPopover.classList.toggle("hidden", !nextOpen);
  els.settingsBtn.setAttribute("aria-expanded", String(nextOpen));
}

function closeSettings() {
  toggleSettings(false);
}

async function bootstrap() {
  try {
    const res = await fetch("/api/config");
    if (!res.ok) throw new Error("Failed to load config");
    const cfg = await res.json();
    state.config = cfg;
    state.settings = { ...cfg.defaults };
    state.curatedSuggestions = Array.isArray(cfg.suggestions) ? cfg.suggestions : [];
    state.evalSuggestions = Array.isArray(cfg.eval_questions) ? cfg.eval_questions : [];
    state.evalTotal = Number(cfg.eval_total || 0);

    document.title = cfg.title || "Next Lab Assistant";
    els.brandTitle.textContent = cfg.title || "Next Lab Assistant";
    els.brandModel.textContent = cfg.model || "";
    els.rerankModelLabel.textContent = cfg.rerank_model || "";
    els.settingsMeta.textContent = `${cfg.backend} · ${cfg.rag_dir}`;

    syncSettingsUI();
    renderSuggestions();
  } catch {
    els.suggestionsStage.classList.add("hidden");
  }
}

/* Event Wiring */
els.composerForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.streaming) {
    state.abortController?.abort();
    return;
  }
  sendPrompt();
});

els.promptInput.addEventListener("input", () => {
  autoResizeInput();
  syncSendButton();
});

els.promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!state.streaming && els.promptInput.value.trim()) {
      sendPrompt();
    }
  }
});

els.quickMode.addEventListener("change", () => {
  state.settings.mode = els.quickMode.value;
  syncSettingsUI();
});

els.rerankToggle.addEventListener("click", () => {
  state.settings.rerank = !state.settings.rerank;
  syncSettingsUI();
});

els.newChatBtn.addEventListener("click", () => {
  startNewChat();
});

els.brandTitle.addEventListener("click", (event) => {
  event.preventDefault();
  startNewChat();
});

els.settingsBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  toggleSettings();
});

document.addEventListener("click", (event) => {
  if (
    !els.settingsPopover.classList.contains("hidden") &&
    !els.settingsPopover.contains(event.target) &&
    event.target !== els.settingsBtn
  ) {
    closeSettings();
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !els.settingsPopover.classList.contains("hidden")) {
    closeSettings();
    els.settingsBtn.focus();
  }
});

els.suggestionTabs.addEventListener("click", (event) => {
  const tab = event.target.closest("[role='tab']");
  if (!tab) return;
  const kind = tab.dataset.kind;
  if (kind && kind !== state.suggestionKind) {
    state.suggestionKind = kind;
    renderSuggestions();
  }
});

els.shuffleBtn.addEventListener("click", () => {
  shuffleEvalQuestions();
});

els.threadScroll.addEventListener("scroll", () => {
  if (state.hasMessages) {
    els.topbar.classList.toggle("is-scrolled", els.threadScroll.scrollTop > 8);
    state.stickToBottom = isNearBottom();
  }
});

bootstrap();
syncSendButton();
