document.addEventListener("DOMContentLoaded", () => {
    // --- DOM Elements ---
    const topicInput = document.getElementById("topic-input");
    const startResearchBtn = document.getElementById("start-research-btn");
    const contentWrapper = document.querySelector(".content-wrapper");
    const logWrapper = document.getElementById("log-wrapper");
    const latestLog = document.getElementById("latest-log");
    const toggleLogsBtn = document.getElementById("toggle-logs-btn");
    const logHistory = document.getElementById("log-history");
    
    // --- State ---
    let abortController = null;
    const API_URL = window.location.origin;
    let logMessages = [];

    // --- Functions ---

    /**
     * Creates and appends the research report container.
     * @returns {HTMLElement} The container for the report.
     */
    const createReportContainer = () => {
        // Remove existing report if one exists
        const existingReport = document.getElementById("report-container");
        if (existingReport) {
            existingReport.remove();
        }

        const reportContainer = document.createElement("div");
        reportContainer.id = "report-container";
        reportContainer.className = "report-container";
        contentWrapper.appendChild(reportContainer);
        return reportContainer;
    };

    /**
     * Displays the research report.
     * @param {string} report - The markdown report from the agent.
     */
    const displayReport = (report) => {
        const reportContainer = createReportContainer();
        reportContainer.innerHTML = marked.parse(report);
        
    };

    /**
     * Displays an error message.
     * @param {string} message - The error message to display.
     */
    const displayError = (message) => {
        const reportContainer = createReportContainer();
        reportContainer.innerHTML = `<p class="error">${message}</p>`;
    };
    
    /**
     * Handles the research form submission.
     */
    const handleResearchSubmit = async () => {
        const topic = topicInput.value.trim();
        if (!topic) return;

        startResearchBtn.disabled = true;
        startResearchBtn.classList.add('loading');
        topicInput.disabled = true;
        logWrapper.style.display = "block";
        latestLog.textContent = "";
        logHistory.innerHTML = "";
        logMessages = [];
        document.getElementById("welcome-message").style.display = "none"; // Hide welcome message
        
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
                            
                            if (event === "log") {
                                latestLog.textContent = data.log;
                                logMessages.push(data.log);
                                updateLogHistory();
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
        } catch (error) {
            if (error.name !== "AbortError") {
                console.error("Error starting research:", error);
                displayError(`Error: ${error.message}`);
            }
        }
    };

    const resetUI = () => {
        startResearchBtn.disabled = false;
        startResearchBtn.classList.remove('loading');
        topicInput.disabled = false;
        abortController = null;
        logWrapper.style.display = "none";
    };

    const updateLogHistory = () => {
        logHistory.innerHTML = "";
        const recentLogs = logMessages.slice(-5);
        recentLogs.forEach(log => {
            const logEntry = document.createElement("p");
            logEntry.textContent = log;
            logHistory.appendChild(logEntry);
        });
    };
    
    // --- Event Listeners ---

    toggleLogsBtn.addEventListener("click", () => {
        const isHidden = logHistory.style.display === "none";
        logHistory.style.display = isHidden ? "block" : "none";
    });

    startResearchBtn.addEventListener("click", handleResearchSubmit);
    
    topicInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleResearchSubmit();
        }
    });
});