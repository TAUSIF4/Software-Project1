const predictionForm = document.getElementById("predictionForm");
const retrainButton = document.getElementById("retrainButton");
const refreshHistoryButton = document.getElementById("refreshHistory");
const historyList = document.getElementById("historyList");

const resultName = document.getElementById("resultName");
const resultScore = document.getElementById("resultScore");
const resultLabel = document.getElementById("resultLabel");
const statusMessage = document.getElementById("statusMessage");
const maeValue = document.getElementById("maeValue");
const r2Value = document.getElementById("r2Value");

const labelStyles = {
  Excellent: {
    background: "rgba(11, 110, 79, 0.12)",
    color: "#0b6e4f",
  },
  Good: {
    background: "rgba(38, 84, 124, 0.12)",
    color: "#26547c",
  },
  Average: {
    background: "rgba(244, 162, 89, 0.18)",
    color: "#a75c19",
  },
  "Needs Improvement": {
    background: "rgba(171, 42, 28, 0.12)",
    color: "#ab2a1c",
  },
};

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("is-error", isError);
}

function updateBadge(label) {
  const styles = labelStyles[label] || {
    background: "rgba(23, 32, 51, 0.08)",
    color: "#172033",
  };

  resultLabel.textContent = label;
  resultLabel.style.background = styles.background;
  resultLabel.style.color = styles.color;
}

function renderHistoryItem(entry) {
  return `
    <div class="history-item">
      <div>
        <strong>${entry.student_name}</strong>
        <p>${entry.performance_label}</p>
      </div>
      <div class="history-meta">
        <strong>${Number(entry.predicted_score).toFixed(2)}</strong>
        <span>${new Date(entry.created_at.replace(" ", "T") + "Z").toLocaleString()}</span>

      </div>
    </div>
  `;
}

async function loadHistory() {
  historyList.innerHTML = "<p class='muted'>Loading recent predictions...</p>";

  try {
    const response = await fetch("/api/history");
    const data = await response.json();

    if (!data.length) {
      historyList.innerHTML = "<p class='muted'>No predictions stored yet.</p>";
      return;
    }

    historyList.innerHTML = data.map(renderHistoryItem).join("");
  } catch (error) {
    historyList.innerHTML = "<p class='muted'>Unable to load history right now.</p>";
  }
}

predictionForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const formData = new FormData(predictionForm);
  const payload = Object.fromEntries(formData.entries());

  ["hours_studied", "attendance", "previous_score", "sleep_hours"].forEach((field) => {
    payload[field] = Number(payload[field]);
  });

  ["assignments_completed", "sample_question_papers_practiced", "extracurricular_activities"].forEach(
    (field) => {
      payload[field] = parseInt(payload[field], 10);
    }
  );

  setStatus("Generating prediction...");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    resultName.textContent = data.student_name;
    resultScore.textContent = Number(data.predicted_score).toFixed(2);
    updateBadge(data.performance_label);
    setStatus("Prediction saved successfully.");
    loadHistory();
  } catch (error) {
    setStatus(error.message, true);
  }
});

retrainButton.addEventListener("click", async () => {
  setStatus("Retraining model with generated dataset...");

  try {
    const response = await fetch("/api/retrain", { method: "POST" });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Retraining failed.");
    }

    maeValue.textContent = data.metrics.mae;
    r2Value.textContent = data.metrics.r2;
    setStatus(data.message);
  } catch (error) {
    setStatus(error.message, true);
  }
});

refreshHistoryButton.addEventListener("click", loadHistory);
updateBadge("No prediction yet");
loadHistory();
