document.addEventListener("DOMContentLoaded", () => {
  const topicInput = document.getElementById("topic-input");
  const startResearchBtn = document.getElementById("start-research-btn");
  const researchForm = document.getElementById("research-form");
  const reportContainer = document.getElementById("report-container");
  const loadingIndicator = document.getElementById("loading-indicator");

  const API_URL = window.location.origin;

  researchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const topic = topicInput.value.trim();
    if (!topic) {
      alert("Please enter a research topic.");
      return;
    }

    reportContainer.innerHTML = "";
    loadingIndicator.style.display = "block";
    startResearchBtn.disabled = true;
    topicInput.disabled = true;

    try {
      const response = await fetch(`${API_URL}/research`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      displayReport(data.report);
    } catch (error) {
      console.error("Error starting research:", error);
      reportContainer.innerHTML = `<p class="error">Error: ${error.message}</p>`;
    } finally {
      loadingIndicator.style.display = "none";
      startResearchBtn.disabled = false;
      topicInput.disabled = false;
    }
  });

  function displayReport(report) {
    // Using marked library for markdown rendering
    reportContainer.innerHTML = marked.parse(report);
  }
});
