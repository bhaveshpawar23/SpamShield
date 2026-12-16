const API_URL = "https://spamshield-backend-k8ob.onrender.com";

/* =========================
   GET ELEMENTS
========================= */

const messageInput = document.getElementById("message");

const charCounter = document.getElementById("chars");

const analyzeButton = document.getElementById("analyze");

const resultBox = document.getElementById("result");

const searchInput = document.getElementById("search");

const table =
  document.getElementById("table") || document.getElementById("dataTable");

const tableBody = table ? table.querySelector("tbody") : null;

/* =========================
   CHARACTER COUNT
========================= */

if (messageInput && charCounter) {
  messageInput.addEventListener("input", function () {
    charCounter.textContent = messageInput.value.length + " CHARS";
  });

  charCounter.textContent = messageInput.value.length + " CHARS";
}

/* =========================
   MESSAGE ANALYSIS
========================= */

if (analyzeButton) {
  analyzeButton.addEventListener("click", analyzeMessage);
}

async function analyzeMessage() {
  if (!messageInput) {
    return;
  }

  const message = messageInput.value.trim();

  if (!message) {
    alert("Please enter a message.");

    return;
  }

  if (analyzeButton) {
    analyzeButton.disabled = true;

    analyzeButton.innerHTML = "ANALYZING...";
  }

  try {
    const response = await fetch(API_URL + "/predict", {
      method: "POST",

      headers: {
        "Content-Type": "application/json",
      },

      body: JSON.stringify({
        message: message,
      }),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    displayPrediction(data);
  } catch (error) {
    console.error("Prediction Error:", error);

    if (resultBox) {
      resultBox.className = "empty";

      resultBox.innerHTML = `

        <div class="symbol">
          !
        </div>

        <div>

          <b>
            BACKEND CONNECTION ERROR
          </b>

          <p>
            ${escapeHTML(error.message)}
          </p>

        </div>

      `;
    }
  } finally {
    if (analyzeButton) {
      analyzeButton.disabled = false;

      analyzeButton.innerHTML = "ANALYZE <span>→</span>";
    }
  }
}

/* =========================
   DISPLAY PREDICTION
========================= */

function displayPrediction(data) {
  if (!resultBox) {
    return;
  }

  const prediction = String(data.prediction || "").toLowerCase();

  const isSpam = prediction === "spam";

  const resultClass = isSpam ? "spam" : "normal";

  const resultCode = isSpam ? "01" : "00";

  const description = isSpam
    ? "Suspicious message pattern detected."
    : "No significant spam pattern detected.";

  const confidence = Number(data.confidence || 0);

  resultBox.className = "prediction " + resultClass;

  resultBox.innerHTML = `

    <div class="prediction-left">

      <div class="code">

        ${resultCode}

      </div>


      <div>

        <div class="prediction-label">

          CLASSIFICATION RESULT

        </div>


        <h2>

          ${prediction.toUpperCase()}

        </h2>


        <p>

          ${description}

        </p>

      </div>

    </div>


    <div class="confidence">

      <div class="confidence-value">

        ${confidence}
        <small>%</small>

      </div>


      <div class="confidence-text">

        MODEL CONFIDENCE

      </div>


      <div class="confidence-line">

        <span
          style="
            width:${confidence}%;
          "
        ></span>

      </div>

    </div>

  `;
}

/* =========================
   LOAD STATISTICS
========================= */

async function loadStats() {
  try {
    const response = await fetch(API_URL + "/stats");

    if (!response.ok) {
      throw new Error("Could not load statistics.");
    }

    const stats = await response.json();

    const total = document.getElementById("total");

    const spam = document.getElementById("spam");

    const normal = document.getElementById("normal");

    const count = document.getElementById("count");

    if (total) {
      total.textContent = stats.total;
    }

    if (spam) {
      spam.textContent = stats.spam;
    }

    if (normal) {
      normal.textContent = stats.normal;
    }

    if (count) {
      count.textContent = stats.total + " RECORDS";
    }

    console.log("Statistics loaded:", stats);
  } catch (error) {
    console.error("Statistics Error:", error);
  }
}

/* =========================
   LOAD DATASET
========================= */

async function loadDataset() {
  if (!tableBody) {
    console.error("Dataset table body not found.");

    return;
  }

  try {
    const response = await fetch(API_URL + "/dataset");

    if (!response.ok) {
      throw new Error("Could not load dataset.");
    }

    const data = await response.json();

    console.log("Dataset loaded:", data);

    tableBody.innerHTML = "";

    if (!Array.isArray(data) || data.length === 0) {
      tableBody.innerHTML = `

        <tr>

          <td
            colspan="3"
            style="
              text-align:center;
              padding:30px;
              color:#7b838d;
            "
          >

            No dataset records found.

          </td>

        </tr>

      `;

      return;
    }

    data.forEach(function (row, index) {
      const tr = document.createElement("tr");

      const label = String(row.label || "").toLowerCase();

      const labelClass = label === "spam" ? "spam" : "normal";

      const displayLabel = label === "ham" ? "NORMAL" : label.toUpperCase();

      tr.innerHTML = `

          <td>

            ${String(index + 1).padStart(2, "0")}

          </td>


          <td>

            <span
              class="tag ${labelClass}"
            >

              ${displayLabel}

            </span>

          </td>


          <td>

            ${escapeHTML(row.message || "")}

          </td>

        `;

      tableBody.appendChild(tr);
    });
  } catch (error) {
    console.error("Dataset Error:", error);

    tableBody.innerHTML = `

      <tr>

        <td
          colspan="3"
          style="
            text-align:center;
            padding:30px;
            color:#ff647c;
          "
        >

          Dataset could not be loaded.

        </td>

      </tr>

    `;
  }
}

/* =========================
   LOAD MODEL METRICS
========================= */

async function loadMetrics() {
  try {
    const response = await fetch(API_URL + "/metrics");

    if (!response.ok) {
      throw new Error("Could not load model metrics.");
    }

    const metrics = await response.json();

    console.log("Metrics loaded:", metrics);

    /* ACCURACY */

    const accuracy = document.getElementById("accuracy");

    if (accuracy) {
      accuracy.textContent = formatMetric(metrics.accuracy);
    }

    /* PRECISION */

    const precision = document.getElementById("precision");

    if (precision) {
      precision.textContent = formatMetric(metrics.precision);
    }

    /* RECALL */

    const recall = document.getElementById("recall");

    if (recall) {
      recall.textContent = formatMetric(metrics.recall);
    }

    /* F1 SCORE */

    const f1 =
      document.getElementById("f1") || document.getElementById("f1Score");

    if (f1) {
      f1.textContent = formatMetric(metrics.f1_score);
    }

    /* CONFUSION MATRIX */

    const matrix = metrics.confusion_matrix;

    if (Array.isArray(matrix) && matrix.length >= 2) {
      const cm00 = document.getElementById("cm00");

      const cm01 = document.getElementById("cm01");

      const cm10 = document.getElementById("cm10");

      const cm11 = document.getElementById("cm11");

      if (cm00) {
        cm00.textContent = matrix[0][0];
      }

      if (cm01) {
        cm01.textContent = matrix[0][1];
      }

      if (cm10) {
        cm10.textContent = matrix[1][0];
      }

      if (cm11) {
        cm11.textContent = matrix[1][1];
      }
    }
  } catch (error) {
    console.error("Metrics Error:", error);
  }
}

/* =========================
   FORMAT METRICS
========================= */

function formatMetric(value) {
  const number = Number(value);

  if (Number.isNaN(number)) {
    return "--";
  }

  return number + "%";
}

/* =========================
   SEARCH DATASET
========================= */

if (searchInput) {
  searchInput.addEventListener("input", function () {
    const query = searchInput.value.toLowerCase().trim();

    const rows = document.querySelectorAll(
      "#table tbody tr, #dataTable tbody tr",
    );

    rows.forEach(function (row) {
      const rowText = row.textContent.toLowerCase();

      row.style.display = rowText.includes(query) ? "" : "none";
    });
  });
}

/* =========================
   ESCAPE HTML
========================= */

function escapeHTML(value) {
  return String(value)
    .replaceAll("&", "&amp;")

    .replaceAll("<", "&lt;")

    .replaceAll(">", "&gt;")

    .replaceAll('"', "&quot;")

    .replaceAll("'", "&#039;");
}

/* =========================
   LOAD APPLICATION DATA
========================= */

document.addEventListener("DOMContentLoaded", function () {
  loadStats();

  loadDataset();

  loadMetrics();
});
