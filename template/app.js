document.addEventListener("DOMContentLoaded", () => {
    // --- DOM Elements ---
    const topicInput = document.getElementById("topic-input");
    const startResearchBtn = document.getElementById("start-research-btn");
    const contentWrapper = document.querySelector(".content-wrapper");
    
    // --- State ---
    let abortController = null;
    const API_URL = window.location.origin;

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

            const data = await response.json();
            displayReport(data.report);

        } catch (error) {
            if (error.name !== "AbortError") {
                console.error("Error starting research:", error);
                displayError(`Error: ${error.message}`);
            }
        } finally {
            startResearchBtn.disabled = false;
            startResearchBtn.classList.remove('loading');
            topicInput.disabled = false;
            abortController = null;
        }
    };
    
    // --- Event Listeners ---

    startResearchBtn.addEventListener("click", handleResearchSubmit);
    
    topicInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleResearchSubmit();
        }
    });
});