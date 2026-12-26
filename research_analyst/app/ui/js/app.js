"use strict";

(() => {
  const POLL_INTERVAL_MS = 1500;
  const MAX_STATUS_RETRIES = 3;

  const elements = {
    form: document.querySelector("#research-form"),
    query: document.querySelector("#research-query"),
    depth: document.querySelector("#research-depth"),
    model: document.querySelector("#gemini-model"),
    startButton: document.querySelector("#start-button"),
    backendStatus: document.querySelector("#backend-status"),
    backendStatusText: document.querySelector("#backend-status-text"),
    progressPanel: document.querySelector("#progress-panel"),
    progressState: document.querySelector("#progress-state"),
    progressStage: document.querySelector("#progress-stage"),
    progressMessage: document.querySelector("#progress-message"),
    progressError: document.querySelector("#progress-error"),
    progressIndicator: document.querySelector("#progress-indicator"),
    taskId: document.querySelector("#task-id"),
    reportPanel: document.querySelector("#report-panel"),
    reportContent: document.querySelector("#report-content"),
    reportHeading: document.querySelector("#report-heading"),
    emptyState: document.querySelector("#empty-state"),
    copyButton: document.querySelector("#copy-button"),
    downloadButton: document.querySelector("#download-button"),
    newResearchButton: document.querySelector("#new-research-button"),
  };

  let taskId = null;
  let pollTimer = null;
  let statusRetries = 0;
  let reportText = "";

  function setBackendStatus(online, message) {
    elements.backendStatus.classList.toggle("online", online);
    elements.backendStatus.classList.toggle("offline", !online);
    elements.backendStatusText.textContent = message;
  }

  function populateModels(health) {
    const models = Array.isArray(health.available_models)
      ? health.available_models
      : [];
    const defaultModel = health.default_model || models[0] || "";
    elements.model.replaceChildren();

    if (models.length === 0) {
      const option = createElement(
        "option",
        "",
        "No model options available"
      );
      option.value = "";
      elements.model.append(option);
      return;
    }

    models.forEach((model) => {
      const option = createElement(
        "option",
        "",
        `${model} (free tier)`
      );
      option.value = model;
      option.selected = model === defaultModel;
      elements.model.append(option);
    });
  }

  async function checkBackend() {
    try {
      const response = await fetch("/api/health", {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error("Health check failed");
      }
      const health = await response.json();
      setBackendStatus(true, `${health.app_name} online`);
      populateModels(health);
    } catch (_error) {
      setBackendStatus(false, "Backend unavailable");
    }
  }

  function setLoading(isLoading) {
    elements.startButton.disabled = isLoading;
    elements.query.disabled = isLoading;
    elements.depth.disabled = isLoading;
    elements.model.disabled = isLoading;
    elements.startButton.textContent = isLoading
      ? "Research running..."
      : "Start Research";
  }

  function showProgress() {
    elements.progressPanel.classList.remove("hidden");
    elements.emptyState.classList.add("hidden");
    elements.reportPanel.classList.add("hidden");
    elements.progressError.classList.add("hidden");
    elements.progressIndicator.classList.remove("complete");
  }

  function showError(message, suggestion = "") {
    elements.progressError.textContent = message;
    if (suggestion) {
      elements.progressError.append(
        document.createTextNode(` ${suggestion}`)
      );
    }
    elements.progressError.classList.remove("hidden");
  }

  function formatStage(stage) {
    const labels = {
      planning: "Planning",
      searching: "Searching",
      extracting: "Extracting",
      analyzing: "Analyzing",
      additional_research: "Additional research",
      generating_report: "Generating report",
      reporting: "Generating report",
      completed: "Completed",
      failed: "Failed",
    };
    return labels[stage] || stage || "Research";
  }

  function updateProgress(status) {
    elements.progressState.textContent =
      status.status === "completed"
        ? "Completed"
        : status.status === "failed"
          ? "Failed"
          : "Running";
    elements.progressStage.textContent = formatStage(status.current_stage);
    elements.progressMessage.textContent =
      status.progress_message || "Research in progress";
    elements.taskId.textContent = `Task: ${status.task_id}`;

    if (status.status === "failed") {
      elements.progressIndicator.classList.add("complete");
      showError(
        status.error || "The research task failed.",
        "Try selecting another Gemini free model and start the research again."
      );
    }
  }

  async function submitResearch(event) {
    event.preventDefault();
    if (elements.startButton.disabled) {
      return;
    }

    const query = elements.query.value.trim();
    if (!query) {
      showProgress();
      showError("Enter a research question before starting.");
      return;
    }

    setLoading(true);
    showProgress();
    elements.progressState.textContent = "Queued";
    elements.progressStage.textContent = "Planning";
    elements.progressMessage.textContent = "Research task queued";
    elements.taskId.textContent = "";

    try {
      const response = await fetch("/api/research", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query,
          research_depth: elements.depth.value,
          model: elements.model.value || null,
        }),
      });
      if (!response.ok) {
        throw new Error(await readApiError(response));
      }
      const accepted = await response.json();
      taskId = accepted.task_id;
      elements.taskId.textContent = `Task: ${taskId}`;
      statusRetries = 0;
      pollStatus();
    } catch (error) {
      setLoading(false);
      showError(error instanceof Error ? error.message : "Unable to start research.");
    }
  }

  async function readApiError(response) {
    try {
      const payload = await response.json();
      return payload.detail || `Request failed (${response.status})`;
    } catch (_error) {
      return `Request failed (${response.status})`;
    }
  }

  async function pollStatus() {
    if (!taskId) {
      return;
    }

    try {
      const response = await fetch(`/api/research/${taskId}`, {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error(await readApiError(response));
      }
      const status = await response.json();
      statusRetries = 0;
      updateProgress(status);

      if (status.status === "completed") {
        stopPolling();
        await fetchResult();
        return;
      }
      if (status.status === "failed") {
        stopPolling();
        setLoading(false);
        return;
      }

      pollTimer = window.setTimeout(pollStatus, POLL_INTERVAL_MS);
    } catch (error) {
      statusRetries += 1;
      if (statusRetries >= MAX_STATUS_RETRIES) {
        stopPolling();
        setLoading(false);
        showError(
          error instanceof Error
            ? error.message
            : "Unable to retrieve research status."
        );
        return;
      }
      pollTimer = window.setTimeout(pollStatus, POLL_INTERVAL_MS);
    }
  }

  function stopPolling() {
    if (pollTimer !== null) {
      window.clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  async function fetchResult() {
    try {
      const response = await fetch(`/api/research/${taskId}/result`, {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) {
        throw new Error(await readApiError(response));
      }
      const report = await response.json();
      renderReport(report);
      setLoading(false);
      elements.progressIndicator.classList.add("complete");
    } catch (error) {
      setLoading(false);
      showError(
        error instanceof Error
          ? error.message
          : "Unable to retrieve the completed report."
      );
    }
  }

  function createElement(tagName, className, text) {
    const element = document.createElement(tagName);
    if (className) {
      element.className = className;
    }
    if (text !== undefined) {
      element.textContent = text;
    }
    return element;
  }

  function appendTextBlock(container, heading, text) {
    const block = createElement("article", "report-block");
    block.append(createElement("h3", "", heading));
    block.append(createElement("p", "report-text", text));
    container.append(block);
  }

  function safeHttpUrl(value) {
    try {
      const url = new URL(value);
      if (url.protocol !== "http:" && url.protocol !== "https:") {
        return null;
      }
      return url.href;
    } catch (_error) {
      return null;
    }
  }

  function renderReport(report) {
    elements.reportContent.replaceChildren();
    elements.reportPanel.classList.remove("hidden");
    elements.progressPanel.classList.add("hidden");
    elements.emptyState.classList.add("hidden");
    elements.downloadButton.href = `/api/research/${taskId}/download`;
    elements.downloadButton.setAttribute("download", `research-${taskId}.md`);

    const title = createElement("h3", "report-title", report.title);
    elements.reportContent.append(title);

    const metadata = createElement("div", "report-meta");
    const metadataValues = [
      report.generated_at,
      report.research_metadata?.research_topic,
      report.research_metadata?.source_count !== undefined
        ? `${report.research_metadata.source_count} sources`
        : null,
    ];
    metadataValues.filter(Boolean).forEach((value) => {
      metadata.append(createElement("span", "meta-chip", String(value)));
    });
    elements.reportContent.append(metadata);

    appendTextBlock(
      elements.reportContent,
      "Executive Summary",
      report.executive_summary
    );

    const sections = Array.isArray(report.sections) ? report.sections : [];
    sections.forEach((section) => {
      appendTextBlock(
        elements.reportContent,
        section.heading,
        section.content
      );
    });

    appendTextBlock(
      elements.reportContent,
      "Conclusion",
      report.conclusion
    );

    const limitations = Array.isArray(report.limitations)
      ? report.limitations
      : [];
    if (limitations.length > 0) {
      appendTextBlock(
        elements.reportContent,
        "Limitations",
        limitations.join("\n")
      );
    }

    const registry = report.source_registry || {};
    const entries = Object.entries(registry);
    if (entries.length > 0) {
      const block = createElement("article", "report-block");
      block.append(createElement("h3", "", "References"));
      const list = createElement("ul", "reference-list");
      entries.forEach(([sourceId, source]) => {
        const url = safeHttpUrl(source.url);
        if (!url) {
          return;
        }
        const item = createElement("li");
        const link = createElement("a", "", source.title || sourceId);
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        item.append(link);
        list.append(item);
      });
      block.append(list);
      elements.reportContent.append(block);
    }

    reportText = buildPlainTextReport(report);
  }

  function buildPlainTextReport(report) {
    const lines = [
      report.title,
      "",
      "Executive Summary",
      report.executive_summary,
      "",
    ];
    (report.sections || []).forEach((section) => {
      lines.push(section.heading, section.content, "");
    });
    lines.push("Conclusion", report.conclusion, "");
    (report.limitations || []).forEach((limitation) => {
      lines.push(`Limitation: ${limitation}`);
    });
    return lines.join("\n");
  }

  async function copyReport() {
    if (!reportText) {
      return;
    }
    try {
      await navigator.clipboard.writeText(reportText);
      elements.copyButton.textContent = "Copied";
    } catch (_error) {
      const textarea = createElement("textarea");
      textarea.value = reportText;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.append(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
      elements.copyButton.textContent = "Copied";
    }
    window.setTimeout(() => {
      elements.copyButton.textContent = "Copy report";
    }, 1800);
  }

  function startNewResearch() {
    stopPolling();
    taskId = null;
    reportText = "";
    setLoading(false);
    elements.form.reset();
    elements.depth.value = "standard";
    elements.model.value = elements.model.options[0]?.value || "";
    elements.reportPanel.classList.add("hidden");
    elements.progressPanel.classList.add("hidden");
    elements.emptyState.classList.remove("hidden");
    elements.query.focus();
  }

  elements.form.addEventListener("submit", submitResearch);
  elements.copyButton.addEventListener("click", copyReport);
  elements.newResearchButton.addEventListener("click", startNewResearch);

  checkBackend();
})();
