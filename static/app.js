document.addEventListener("DOMContentLoaded", () => {
    // --- DOM Elements ---
    const topicInput = document.getElementById("topic-input");
    const startResearchBtn = document.getElementById("start-research-btn");
    const contentWrapper = document.querySelector(".content-wrapper");

    // --- State ---
    let abortController = null;
    let currentResearchId = null;
    let runContainer = null;
    const API_URL = window.location.origin;
    let liveReportEl = null;
    let liveTextEl = null;
    let liveCursorEl = null;
    let reasoningPanelEl = null;
    let reasoningBodyEl = null;
    let hasReceivedToken = false;
    let toolRowCount = 0;

    const TOOL_LABELS = {
        web_search: "Searching web",
        web_scrape: "Reading article",
        arxiv_search: "Searching arXiv",
        semantic_scholar_search: "Searching Semantic Scholar",
        download_paper_pdf: "Downloading PDF",
        chunk_paper_text: "Indexing paper",
        persist_paper: "Saving paper",
    };

    // --- Functions ---

    /**
     * HTML-escapes untrusted (LLM/scrape-sourced) strings before interpolation
     * into sidebar HTML. Reports themselves go through DOMPurify.
     */
    const escapeHtml = (value) =>
        String(value ?? "").replace(/[&<>"']/g, (c) => ({
            "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
        }[c]));

    /**
     * Creates the report container, replacing any live stream in the run.
     * @returns {HTMLElement} The container for the report.
     */
    const createReportContainer = () => {
        const host = ensureRunContainer();
        host.replaceChildren();
        const reportContainer = document.createElement("div");
        reportContainer.className = "report-container";
        host.appendChild(reportContainer);
        return reportContainer;
    };

    const hideWelcome = () => {
        const welcomeMessage = document.getElementById("welcome-message");
        if (welcomeMessage) {
            welcomeMessage.style.display = "none";
        }
    };

    /** Switch to chat layout: right user bubble, left progress thread. */
    const enterChatMode = (topic) => {
        hideWelcome();
        contentWrapper.classList.add("chatting");
        document.body.classList.add("docked");

        const bubble = document.createElement("div");
        bubble.className = "user-bubble";
        bubble.textContent = topic;
        contentWrapper.appendChild(bubble);

        runContainer = null;
        bubble.scrollIntoView({ behavior: "smooth", block: "start" });
    };

    const ensureRunContainer = () => {
        if (!runContainer) {
            runContainer = document.createElement("div");
            runContainer.className = "assistant-msg";
            contentWrapper.appendChild(runContainer);
        }
        return runContainer;
    };

    /** Keep the viewport pinned to new content unless the user scrolled up. */
    const scrollFollow = (el) => {
        const nearBottom =
            window.innerHeight + window.scrollY >= document.body.offsetHeight - 120;
        if (nearBottom) {
            el.scrollIntoView({ block: "end", behavior: "instant" });
        }
    };

    const ensureLiveReport = () => {
        if (liveReportEl) return;
        const container = ensureRunContainer();
        liveReportEl = document.createElement("div");
        liveReportEl.className = "live-report";
        container.appendChild(liveReportEl);
    };

    const ensureReasoningPanel = () => {
        if (reasoningPanelEl) return;
        const container = ensureRunContainer();
        reasoningPanelEl = document.createElement("details");
        reasoningPanelEl.className = "reasoning-panel";
        reasoningPanelEl.open = true;
        const summary = document.createElement("summary");
        summary.textContent = "Reasoning";
        reasoningBodyEl = document.createElement("div");
        reasoningBodyEl.className = "reasoning-body";
        reasoningPanelEl.append(summary, reasoningBodyEl);
        container.appendChild(reasoningPanelEl);
    };

    let liveBuffer = "";
    let liveRenderTimer = null;

    /**
     * Progressive markdown render of the token buffer, throttled. An
     * unclosed trailing ``` fence is held back until it completes so
     * partial mermaid/chart blocks never render as broken figures.
     */
    const scheduleLiveRender = () => {        if (liveRenderTimer) return;
        liveRenderTimer = setTimeout(() => {
            liveRenderTimer = null;
            if (!liveReportEl) return;
            let md = liveBuffer;
            const fences = (md.match(/```/g) || []).length;
            if (fences % 2 === 1) md += "\n```";
            liveReportEl.innerHTML = DOMPurify.sanitize(marked.parse(md));
            const cursor = document.createElement("span");
            cursor.className = "stream-cursor";
            cursor.textContent = "▊";
            liveReportEl.appendChild(cursor);
            enhanceReport(liveReportEl);
            scrollFollow(liveReportEl);
        }, 150);
    };

    const handleTokenEvent = (text) => {
        hideWelcome();
        if (!hasReceivedToken) {
            document
                .querySelectorAll(".reasoning-panel[open]")
                .forEach((p) => (p.open = false));
        }
        hasReceivedToken = true;
        ensureLiveReport();
        liveBuffer += text;
        scheduleLiveRender();
    };

    const finalizeReasoningBlock = () => {
        if (!reasoningPanelEl) return;
        // Drop empty panels instead of stacking blanks.
        if (!reasoningBodyEl?.textContent?.length) {
            reasoningPanelEl.remove();
        }
        reasoningPanelEl = null;
        reasoningBodyEl = null;
    };

    const handleToolStart = ({ run_id, name, input }) => {
        const host = ensureRunContainer();
        finalizeReasoningBlock();
        const row = document.createElement("div");
        row.className = "tool-row pending";
        row.dataset.runId = run_id;
        const label = TOOL_LABELS[name] || name;
        row.innerHTML = `
            <span class="tool-spin" aria-hidden="true"></span>
            <svg class="tool-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
            <span class="tool-name">${escapeHtml(label)}</span>
            ${input ? `<span class="tool-detail">${escapeHtml(input)}</span>` : ""}
        `;
        host.appendChild(row);
        toolRowCount += 1;
        if (toolRowCount > 40) {
            const first = host.querySelector(".tool-row");
            if (first) first.remove();
        }
    };

    const handleToolEnd = ({ run_id }) => {
        const host = ensureRunContainer();
        const row = host.querySelector(`[data-run-id="${run_id}"]`);
        if (row) {
            row.classList.remove("pending");
            row.classList.add("done");
        }
    };

    const handleReasoningEvent = (text) => {
        hideWelcome();
        ensureReasoningPanel();
        reasoningBodyEl.append(document.createTextNode(text));
        reasoningBodyEl.scrollTop = reasoningBodyEl.scrollHeight;
    };

    /** Shared figure/math post-processing for live and final renders. */
    const enhanceReport = (container) => {
        const diagrams = container.querySelectorAll("code.language-mermaid");
        if (diagrams.length > 0 && window.mermaid) {
            mermaid.run({ nodes: diagrams }).catch((e) =>
                console.warn("Mermaid rendering failed:", e)
            );
        }

        container.querySelectorAll("code.language-chart").forEach((el) => {
            try {
                const spec = JSON.parse(el.textContent);
                const canvas = document.createElement("canvas");
                el.replaceWith(canvas);
                new Chart(canvas, {
                    type: "bar",
                    data: {
                        labels: spec.labels,
                        datasets: spec.series.map((s) => ({
                            label: s.name,
                            data: s.data,
                        })),
                    },
                });
            } catch (e) {
                console.warn("Chart rendering failed:", e);
            }
        });

        if (window.SmilesDrawer) {
            const drawer = new SmilesDrawer.SmiDrawer();
            container.querySelectorAll("code.language-smiles").forEach((el) => {
                const div = document.createElement("div");
                div.className = "smiles";
                div.dataset.smiles = el.textContent;
                el.replaceWith(div);
                drawer.draw(div.dataset.smiles, div);
            });
        }

        if (window.renderMathInElement) {
            renderMathInElement(container, {
                delimiters: [
                    { left: "$$", right: "$$", display: true },
                    { left: "$", right: "$", display: false },
                ],
            });
        }
    };

    /**
     * Displays the research report.
     * @param {string} report - The markdown report from the agent.
     */
    const displayReport = (report) => {
        const reportContainer = createReportContainer();
        // Sanitize HTML to prevent XSS attacks using DOM-based parsing
        const html = DOMPurify.sanitize(marked.parse(report), { RETURN_DOM: true });
        while (html.firstChild) {
            reportContainer.appendChild(html.firstChild);
        }

        enhanceReport(reportContainer);

        // Hide welcome message when report is displayed
        hideWelcome();
    };

    /**
     * Displays an error message.
     * @param {string} message - The error message to display.
     */
    const sidebarEl = document.getElementById("sidebar");
    const sidebarArticles = document.getElementById("sidebar-articles");
    const sidebarPapers = document.getElementById("sidebar-papers");
    const sidebarPDFs = document.getElementById("sidebar-pdfs");

    const showSidebar = () => {
        sidebarEl.classList.add("visible");
    };

    const addSidebarItem = (container, html, attrs = {}) => {
        const empty = container.querySelector(".sidebar-empty");
        if (empty) empty.remove();
        const div = document.createElement("div");
        div.className = "sidebar-item";
        div.innerHTML = html;
        Object.assign(div.dataset, attrs);
        container.appendChild(div);
        showSidebar();
    };

    const handleArticlesEvent = (articles) => {
        if (!Array.isArray(articles)) return;
        articles.forEach(a => {
            addSidebarItem(sidebarArticles, `
                <span class="sidebar-item-icon article-icon">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>
                        <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>
                    </svg>
                </span>
                <div class="sidebar-item-content">
                    <div class="sidebar-item-title" title="${escapeHtml(a.title)}">${escapeHtml(a.title || a.url)}</div>
                    <div class="sidebar-item-meta">${escapeHtml(a.source || '')}</div>
                </div>
            `, { url: a.url || '', title: a.title || a.url || '' });
        });
    };

    const handlePaperEvent = (paper) => {
        addSidebarItem(sidebarPapers, `
            <span class="sidebar-item-icon paper-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>
                    <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>
                </svg>
            </span>
            <div class="sidebar-item-content">
                <div class="sidebar-item-title" title="${escapeHtml(paper.title)}">${escapeHtml(paper.title)}</div>
                <div class="sidebar-item-meta">
                    <span class="badge">${escapeHtml(paper.id)}</span>
                    ${paper.year ? `<span>${escapeHtml(paper.year)}</span>` : ''}
                    ${paper.authors?.length ? `<span>${escapeHtml(paper.authors.join(', '))}</span>` : ''}
                </div>
            </div>
        `, {
            url: paper.url || '',
            summary: paper.summary || '',
            meta: [paper.source, paper.year].filter(Boolean).join(' · '),
        });
    };

    const handlePDFExtractedEvent = (pdf) => {
        addSidebarItem(sidebarPDFs, `
            <span class="sidebar-item-icon pdf-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                    <polyline points="14 2 14 8 20 8"/>
                    <line x1="16" y1="13" x2="8" y2="13"/>
                    <line x1="16" y1="17" x2="8" y2="17"/>
                    <polyline points="10 9 9 9 8 9"/>
                </svg>
            </span>
            <div class="sidebar-item-content">
                <div class="sidebar-item-title" title="${escapeHtml(pdf.title)}">${escapeHtml(pdf.title)}</div>
                <div class="sidebar-item-meta">
                    <span class="badge">${escapeHtml(pdf.id)}</span>
                    ${pdf.methodology ? `<span>${escapeHtml(pdf.methodology)}</span>` : ''}
                    ${pdf.pages ? `<span>${escapeHtml(pdf.pages)}</span>` : ''}
                    ${pdf.chunks ? `<span>${escapeHtml(pdf.chunks)}</span>` : ''}
                </div>
            </div>
        `, { url: pdf.url || '', title: pdf.title || '', meta: 'Extracted PDF' });
    };

    const openReader = async ({ title, meta, url, summary }) => {
        const overlay = document.createElement("div");
        overlay.className = "reader-overlay";

        const panel = document.createElement("div");
        panel.className = "reader-panel";
        panel.setAttribute("role", "dialog");
        panel.setAttribute("aria-modal", "true");
        panel.innerHTML = `
            <header class="reader-header">
                <div class="reader-heading">
                    <h2 class="reader-title"></h2>
                    <div class="reader-meta"></div>
                </div>
                <button class="reader-close" aria-label="Close">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <line x1="18" y1="6" x2="6" y2="18"/>
                        <line x1="6" y1="6" x2="18" y2="18"/>
                    </svg>
                </button>
            </header>
            <div class="reader-body"></div>
            <footer class="reader-footer"></footer>
        `;

        panel.querySelector(".reader-title").textContent = title || "Source";
        panel.querySelector(".reader-meta").textContent = meta || "";
        const body = panel.querySelector(".reader-body");
        const footer = panel.querySelector(".reader-footer");

        if (url) {
            footer.innerHTML = `<a href="${escapeHtml(url)}" target="_blank" rel="noopener noreferrer">Open original ↗</a>`;
        }

        const close = () => {
            document.removeEventListener("keydown", onKey);
            overlay.remove();
        };
        const onKey = (e) => {
            if (e.key === "Escape") close();
        };
        overlay.addEventListener("click", (e) => {
            if (e.target === overlay) close();
        });
        panel.querySelector(".reader-close").addEventListener("click", close);
        document.addEventListener("keydown", onKey);

        body.textContent = "Loading…";
        overlay.appendChild(panel);
        document.body.appendChild(overlay);
        panel.querySelector(".reader-close").focus();

        try {
            if (!url && summary) {
                body.classList.remove("reader-frame-host");
                body.textContent = "";
                body.append(summary);
            } else if (url) {
                const frame = document.createElement("iframe");
                frame.className = "reader-frame";
                frame.setAttribute("sandbox", "");
                frame.src = `${API_URL}/preview?url=${encodeURIComponent(url)}`;
                body.replaceWith(frame);
            } else {
                body.textContent = "No preview available for this source.";
            }
        } catch (err) {
            const fallback = document.createElement("p");
            fallback.className = "reader-fallback";
            fallback.textContent = `Could not load content for this source (${err.message}). Use “Open original” to view it externally.`;
            body.replaceWith(fallback);
        }
    };

    [sidebarArticles, sidebarPapers, sidebarPDFs].forEach((container) => {
        container.addEventListener("click", (e) => {
            const item = e.target.closest(".sidebar-item");
            if (!item) return;
            openReader({
                title: item.dataset.title,
                meta: item.dataset.meta,
                url: item.dataset.url,
                summary: item.dataset.summary,
            });
        });
    });

    const displayError = (message) => {
        const reportContainer = createReportContainer();
        reportContainer.innerHTML = `<p class="error">${escapeHtml(message)}</p>`;
        
        // Hide welcome message when error is displayed
        hideWelcome();
    };

    const displayNotice = (message) => {
        const reportContainer = createReportContainer();
        reportContainer.innerHTML = `<p class="notice">${escapeHtml(message)}</p>`;
        hideWelcome();
    };

    const stopResearch = () => {
        if (!abortController) return;
        const researchId = currentResearchId;
        abortController.abort();
        // The closed SSE connection is only a fallback; proxies may delay
        // delivering the disconnect.
        if (researchId) {
            fetch(`${API_URL}/research/${researchId}/stop`, { method: "POST" })
                .catch(() => {});
        }
        displayNotice("Research stopped.");
        resetUI();
    };

    /**
     * Handles the research form submission.
     */
    const handleResearchSubmit = async () => {
        const topic = topicInput.value.trim();
        if (!topic) return;

        topicInput.value = "";
        resizeTopicInput();

        // Reset sidebar
        sidebarEl.classList.remove("visible");
        sidebarArticles.innerHTML = '<div class="sidebar-empty">No articles found yet</div>';
        sidebarPapers.innerHTML = '<div class="sidebar-empty">No papers found yet</div>';
        sidebarPDFs.innerHTML = '<div class="sidebar-empty">No PDFs extracted yet</div>';

        // The button becomes the Stop control while a run is active.
        startResearchBtn.disabled = false;
        startResearchBtn.classList.add('stop');
        startResearchBtn.setAttribute('aria-label', 'Stop research');
        const iconSpan = startResearchBtn.querySelector('.icon');
        if (iconSpan) {
            iconSpan.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><rect x="6" y="6" width="12" height="12" stroke="currentColor" stroke-width="2"/></svg>';
        }
        topicInput.disabled = true;

        liveReportEl = null;
        liveTextEl = null;
        liveCursorEl = null;
        reasoningPanelEl = null;
        reasoningBodyEl = null;
        toolRowCount = 0;
        hasReceivedToken = false;
        liveBuffer = "";
        if (liveRenderTimer) {
            clearTimeout(liveRenderTimer);
            liveRenderTimer = null;
        }
        currentResearchId = null;
        enterChatMode(topic);

        abortController = new AbortController();

        try {
            const response = await fetch(`${API_URL}/research`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ topic }),
                signal: abortController.signal,
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder();
            let buffer = "";

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;

                buffer += decoder.decode(value, { stream: true });
                const lines = buffer.split("\n");
                buffer = lines.pop(); // Keep the last partial line

                for (let i = 0; i < lines.length; i++) {
                    const line = lines[i];
                    if (line.startsWith("event: ")) {
                        const event = line.substring(7).trim();
                        if (i + 1 < lines.length && lines[i + 1].startsWith("data: ")) {
                            const dataLine = lines[i + 1];
                            const data = JSON.parse(dataLine.substring(6).trim());

                            if (event === "start") {
                                currentResearchId = data.research_id;
                            } else if (event === "tool_start") {
                                handleToolStart(data);
                            } else if (event === "tool_end") {
                                handleToolEnd(data);
                            } else if (event === "reasoning") {
                                handleReasoningEvent(data.text);
                            } else if (event === "token") {
                                handleTokenEvent(data.text);
                            } else if (event === "articles") {
                                handleArticlesEvent(data);
                            } else if (event === "paper") {
                                handlePaperEvent(data);
                            } else if (event === "pdf_extracted") {
                                handlePDFExtractedEvent(data);
                            } else if (event === "report") {
                                displayReport(data.report);
                                resetUI();
                            } else if (event === "error") {
                                displayError(data.error);
                                resetUI();
                            }
                            i++; // Skip the data line
                        }
                    }
                }
            }

            // Stream ended without report/error (run cancelled via stop
            // endpoint); restore the UI.
            if (abortController) {
                displayNotice("Research stopped.");
                resetUI();
            }
        } catch (error) {
            if (error.name === "AbortError") {
                displayNotice("Research stopped.");
            } else {
                console.error("Error starting research:", error);
                displayError(`Error: ${error.message}`);
            }
        }
    };

    const resetUI = () => {
        startResearchBtn.disabled = false;
        startResearchBtn.classList.remove('stop');
        startResearchBtn.setAttribute('aria-label', 'Send');
        const iconSpan = startResearchBtn.querySelector('.icon');
        if (iconSpan) {
            iconSpan.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M12 20V4M5 11L12 4L19 11" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';
        }
        topicInput.disabled = false;
        abortController = null;
    };
    
    // --- Event Listeners ---

    startResearchBtn.addEventListener("click", () => {
        if (abortController) {
            stopResearch();
        } else {
            handleResearchSubmit();
        }
    });
    
    topicInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleResearchSubmit();
        }
    });

    const resizeTopicInput = () => {
        topicInput.style.height = "auto";
        topicInput.style.height = `${topicInput.scrollHeight}px`;
    };
    topicInput.addEventListener("input", resizeTopicInput);

    // Add event listeners for prompt pills
    const promptPills = document.querySelectorAll('.prompt-pill');
    promptPills.forEach(pill => {
        pill.addEventListener('click', () => {
            const prompt = pill.getAttribute('data-prompt');
            if (prompt) {
                topicInput.value = prompt;
                handleResearchSubmit();
            }
        });
    });
});