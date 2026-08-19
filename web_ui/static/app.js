document.addEventListener("DOMContentLoaded", () => {
    // State metrics
    let totalInspected = 0;
    let passCount = 0;
    let failCount = 0;

    // DOM Elements
    const partSnEl = document.getElementById("part-sn");
    const overlayEl = document.getElementById("decision-overlay");
    const decisionTextEl = document.getElementById("decision-text");
    const confidenceTextEl = document.getElementById("confidence-text");
    const aiLabelEl = document.getElementById("ai-label");
    const aiLatencyEl = document.getElementById("ai-latency");
    const plcCycleEl = document.getElementById("plc-cycle");

    const kpiTotalEl = document.getElementById("kpi-total");
    const kpiYieldEl = document.getElementById("kpi-yield");
    const kpiPassEl = document.getElementById("kpi-pass");
    const kpiFailEl = document.getElementById("kpi-fail");
    const consoleLogsEl = document.getElementById("console-logs");

    const btnTrigger = document.getElementById("btn-trigger");
    const overrideSnInput = document.getElementById("override-sn");
    const forceDefectInput = document.getElementById("force-defect");

    // Canvas setup
    const canvas = document.getElementById("camera-canvas");
    const ctx = canvas.getContext("2d");

    function drawDefaultFrame() {
        ctx.fillStyle = "#1e293b";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#64748b";
        ctx.font = "14px Segoe UI";
        ctx.textAlign = "center";
        ctx.fillText("READY - AWAITING TWINCAT ADS TRIGGER", canvas.width / 2, canvas.height / 2);
    }
    drawDefaultFrame();

    // Chart.js Setup
    const chartCtx = document.getElementById("telemetryChart").getContext("2d");
    const telemetryChart = new Chart(chartCtx, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "Inference Latency (ms)",
                    borderColor: "#38bdf8",
                    backgroundColor: "rgba(56, 189, 248, 0.1)",
                    data: [],
                    tension: 0.3
                },
                {
                    label: "PLC Cycle Time (ms)",
                    borderColor: "#a855f7",
                    backgroundColor: "rgba(168, 85, 247, 0.1)",
                    data: [],
                    tension: 0.3
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { grid: { color: "#334155" }, ticks: { color: "#94a3b8" } },
                y: { grid: { color: "#334155" }, ticks: { color: "#94a3b8" }, beginAtZero: true }
            },
            plugins: { legend: { labels: { color: "#f8fafc" } } }
        }
    });

    // WebSocket Connection
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${protocol}//${window.location.host}/ws/telemetry`;
    let ws;

    function connectWebSocket() {
        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            logConsole("Connected to ATF WebSocket Telemetry Gateway.", "log-info");
        };

        ws.onmessage = (event) => {
            const msg = JSON.parse(event.data);
            if (msg.type === "INSPECTION_EVENT") {
                handleInspectionEvent(msg.data);
            }
        };

        ws.onclose = () => {
            logConsole("WebSocket connection lost. Reconnecting in 3s...", "log-fail");
            setTimeout(connectWebSocket, 3000);
        };
    }
    connectWebSocket();

    function handleInspectionEvent(data) {
        totalInspected++;
        const isPass = data.result_code === 1;
        if (isPass) passCount++; else failCount++;

        // Update KPIs
        kpiTotalEl.textContent = totalInspected;
        kpiPassEl.textContent = passCount;
        kpiFailEl.textContent = failCount;
        const yieldRate = ((passCount / totalInspected) * 100).toFixed(1);
        kpiYieldEl.textContent = `${yieldRate}%`;

        // Update Overlay & Labels
        partSnEl.textContent = `SN: ${data.serial_number}`;
        aiLabelEl.textContent = data.label;
        aiLatencyEl.textContent = `${data.latency_ms} ms`;
        plcCycleEl.textContent = `${data.total_cycle_ms} ms`;

        if (isPass) {
            overlayEl.className = "overlay overlay-pass";
            decisionTextEl.textContent = "PASS";
        } else {
            overlayEl.className = "overlay overlay-fail";
            decisionTextEl.textContent = "REJECT";
        }
        confidenceTextEl.textContent = `${(data.confidence * 100).toFixed(1)}%`;

        // Draw Canvas Frame
        ctx.fillStyle = isPass ? "#064e3b" : "#7f1d1d";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = "#ffffff";
        ctx.font = "20px monospace";
        ctx.textAlign = "center";
        ctx.fillText(`FRAME CAPTURE: ${data.serial_number}`, canvas.width / 2, canvas.height / 2 - 10);
        ctx.font = "14px Segoe UI";
        ctx.fillText(`RESULT: ${data.label} (${(data.confidence * 100).toFixed(1)}%)`, canvas.width / 2, canvas.height / 2 + 20);

        // Update Chart
        const timestampLabel = new Date().toLocaleTimeString();
        if (telemetryChart.data.labels.length > 10) {
            telemetryChart.data.labels.shift();
            telemetryChart.data.datasets[0].data.shift();
            telemetryChart.data.datasets[1].data.shift();
        }
        telemetryChart.data.labels.push(timestampLabel);
        telemetryChart.data.datasets[0].data.push(data.latency_ms);
        telemetryChart.data.datasets[1].data.push(data.total_cycle_ms);
        telemetryChart.update();

        // Console Log
        const logClass = isPass ? "log-pass" : "log-fail";
        logConsole(`[PLC-ADS] SN: ${data.serial_number} | Result: ${data.label} | Latency: ${data.latency_ms}ms`, logClass);
    }

    function logConsole(msg, className = "log-item") {
        const p = document.createElement("p");
        p.className = `log-item ${className}`;
        p.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
        consoleLogsEl.appendChild(p);
        consoleLogsEl.scrollTop = consoleLogsEl.scrollHeight;
    }

    // Manual Trigger Click
    btnTrigger.addEventListener("click", async () => {
        const sn = overrideSnInput.value || "MANUAL-001";
        const forceDefect = forceDefectInput.checked;

        try {
            const res = await fetch("/api/trigger", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ serial_number: sn, force_defect: forceDefect })
            });
            const data = await res.json();
            logConsole(`Manual Trigger Dispatched: ${data.serial_number}`, "log-info");
        } catch (e) {
            logConsole(`Error triggering manual inspection: ${e}`, "log-fail");
        }
    });
});
