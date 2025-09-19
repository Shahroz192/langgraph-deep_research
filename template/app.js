document.addEventListener("DOMContentLoaded", () => {
  const topicInput = document.getElementById("topic-input");
  const startResearchBtn = document.getElementById("start-research-btn");
  const researchForm = document.getElementById("research-form");
  const reportContainer = document.getElementById("report-container");
  const loadingIndicator = document.getElementById("loading-indicator");
  const exportOptions = document.getElementById("export-options");
  const exportMarkdownBtn = document.getElementById("export-markdown");
  const exportHtmlBtn = document.getElementById("export-html");
  const progressContainer = document.createElement("div");
  progressContainer.id = "progress-container";
  progressContainer.style.display = "none";
  progressContainer.style.margin = "20px 0";
  progressContainer.style.padding = "15px";
  progressContainer.style.backgroundColor = "#f8f9fa";
  progressContainer.style.border = "1px solid #dee2e6";
  progressContainer.style.borderRadius = "5px";
  loadingIndicator.parentNode.insertBefore(progressContainer, loadingIndicator.nextSibling);

  const API_URL = window.location.origin;
  let currentResearchId = null;
  let websocket = null;
  let clientId = null;

  researchForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const topic = topicInput.value.trim();
    if (!topic) {
      alert("Please enter a research topic.");
      return;
    }

    reportContainer.innerHTML = "";
    progressContainer.innerHTML = "";
    progressContainer.style.display = "none";
    loadingIndicator.style.display = "block";
    exportOptions.style.display = "none";
    startResearchBtn.disabled = true;
    topicInput.disabled = true;

    // Generate a unique client ID for WebSocket connection
    clientId = 'client_' + Date.now() + '_' + Math.random().toString(36).substr(2, 9);
    
    // Connect to WebSocket for real-time progress updates
    connectWebSocket(clientId);

    try {
      const response = await fetch(`${API_URL}/research`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic, client_id: clientId }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      currentResearchId = data.research_id;
      displayReport(data.report);
      
      // Show export options after successful research
      exportOptions.style.display = "block";
    } catch (error) {
      console.error("Error starting research:", error);
      reportContainer.innerHTML = `<p class="error">Error: ${error.message}</p>`;
    } finally {
      loadingIndicator.style.display = "none";
      progressContainer.style.display = "none";
      startResearchBtn.disabled = false;
      topicInput.disabled = false;
      
      // Close WebSocket connection
      if (websocket) {
        websocket.close();
        websocket = null;
      }
    }
  });

  function connectWebSocket(clientId) {
    // Close existing WebSocket connection if any
    if (websocket) {
      websocket.close();
    }
    
    // Create new WebSocket connection
    const wsUrl = `${API_URL.replace('http', 'ws')}/ws/${clientId}`;
    websocket = new WebSocket(wsUrl);
    
    websocket.onopen = function(event) {
      console.log("WebSocket connection established");
    };
    
    websocket.onmessage = function(event) {
      const data = JSON.parse(event.data);
      handleProgressUpdate(data);
    };
    
    websocket.onerror = function(error) {
      console.error("WebSocket error:", error);
    };
    
    websocket.onclose = function(event) {
      console.log("WebSocket connection closed");
    };
  }

  function handleProgressUpdate(data) {
    if (data.type === "progress") {
      // Show progress container
      progressContainer.style.display = "block";
      
      // Add progress message
      const progressMessage = document.createElement("div");
      progressMessage.textContent = data.message;
      progressMessage.style.marginBottom = "5px";
      progressContainer.appendChild(progressMessage);
      
      // Scroll to bottom of progress container
      progressContainer.scrollTop = progressContainer.scrollHeight;
    } else if (data.type === "phase") {
      // Show phase information
      const phaseMessage = document.createElement("div");
      phaseMessage.innerHTML = `<strong>Phase:</strong> ${data.phase}`;
      phaseMessage.style.marginBottom = "5px";
      phaseMessage.style.fontStyle = "italic";
      progressContainer.appendChild(phaseMessage);
      
      // Scroll to bottom of progress container
      progressContainer.scrollTop = progressContainer.scrollHeight;
    } else if (data.type === "complete") {
      // Research completed
      const completeMessage = document.createElement("div");
      completeMessage.innerHTML = `<strong>✓ ${data.message}</strong>`;
      completeMessage.style.marginBottom = "5px";
      completeMessage.style.color = "#28a745";
      progressContainer.appendChild(completeMessage);
      
      // Scroll to bottom of progress container
      progressContainer.scrollTop = progressContainer.scrollHeight;
    } else if (data.type === "error") {
      // Error occurred
      const errorMessage = document.createElement("div");
      errorMessage.innerHTML = `<strong>✗ Error:</strong> ${data.message}`;
      errorMessage.style.marginBottom = "5px";
      errorMessage.style.color = "#dc3545";
      progressContainer.appendChild(errorMessage);
      
      // Scroll to bottom of progress container
      progressContainer.scrollTop = progressContainer.scrollHeight;
    }
  }

  // Export functionality
  exportMarkdownBtn.addEventListener("click", () => {
    if (currentResearchId) {
      window.location.href = `${API_URL}/export/${currentResearchId}?format=markdown`;
    }
  });

  exportHtmlBtn.addEventListener("click", () => {
    if (currentResearchId) {
      window.location.href = `${API_URL}/export/${currentResearchId}?format=html`;
    }
  });

  function displayReport(report) {
    // Using marked library for markdown rendering
    reportContainer.innerHTML = marked.parse(report);
  }
});