"""Interfaz web de VoiceGuard-AI (JavaScript vanilla).

Maneja:
- Selección y arrastre de archivos de audio (.wav, .mp3, .ogg, .m4a)
- Previsualización con elemento <audio>
- Envío al endpoint POST /v1/forensics/analyze
- Renderizado del ForensicVerdict (riesgo, vishing, confianza, métricas acústicas,
  transcripción y modelo OpenRouter)
"""

(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneText = document.getElementById("dropzoneText");
  const fileName = document.getElementById("fileName");
  const previewContainer = document.getElementById("previewContainer");
  const audioPreview = document.getElementById("audioPreview");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const statusText = document.getElementById("statusText");
  const resultsCard = document.getElementById("resultsCard");
  const errorMessage = document.getElementById("errorMessage");

  let selectedFile = null;

  // ------------------------------------------------------------------ #
  // Drag & drop
  // ------------------------------------------------------------------ #
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files.length) handleFile(files[0]);
  });

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });

  function handleFile(file) {
    const allowed = ["audio/wav", "audio/mpeg", "audio/ogg", "audio/mp4", "video/mp4"];
    if (!allowed.includes(file.type) && !/\.(wav|mp3|ogg|m4a)$/i.test(file.name)) {
      showError("Formato no soportado. Usa .wav, .mp3, .ogg o .m4a");
      return;
    }
    selectedFile = file;
    dropzoneText.textContent = "Archivo seleccionado";
    fileName.textContent = file.name;
    fileName.style.color = "var(--text)";
    analyzeBtn.disabled = false;
    statusText.textContent = "";

    const url = URL.createObjectURL(file);
    audioPreview.src = url;
    previewContainer.classList.remove("hidden");

    resultsCard.classList.add("hidden");
    errorMessage.classList.add("hidden");
    errorMessage.textContent = "";
  }

  // ------------------------------------------------------------------ #
  // Analizar
  // ------------------------------------------------------------------ #
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analizando...";
    statusText.textContent = "Enviando al servidor...";
    resultsCard.classList.add("hidden");
    errorMessage.classList.add("hidden");

    const formData = new FormData();
    formData.append("file", selectedFile);

    const speakerId = document.getElementById("speakerId").value.trim();
    if (speakerId) formData.append("speaker_id", speakerId);

    const refEmbedding = document.getElementById("referenceEmbedding").value.trim();
    if (refEmbedding) formData.append("reference_embedding", refEmbedding);

    try {
      const resp = await fetch("/v1/forensics/analyze", {
        method: "POST",
        body: formData,
      });

      if (!resp.ok) {
        const detail = (await resp.json().catch(() => ({}))).detail || resp.statusText;
        throw new Error(`Error ${resp.status}: ${detail}`);
      }

      const verdict = await resp.json();
      renderVerdict(verdict);
      statusText.textContent = "Análisis completado.";
    } catch (err) {
      showError(err.message);
      statusText.textContent = "";
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analizar audio";
    }
  });

  // ------------------------------------------------------------------ #
  // Renderizado del veredicto
  // ------------------------------------------------------------------ #
  function renderVerdict(v) {
    // Campos principales
    setText("riskValue", v.risk_level || "—");
    setBadge("isVishingValue", v.is_vishing === true ? "Sí" : "No", v.is_vishing === true);
    setText("confidenceValue", v.confidence_score != null ? (v.confidence_score * 100).toFixed(1) + "%" : "—");
    setText("audioIdValue", v.audio_id || "—");

    // Métricas acústicas
    const am = v.acoustic_metrics || {};
    setText("spoofValue", am.spoof_probability != null ? (am.spoof_probability * 100).toFixed(1) + "%" : "—");
    setBadge("isSpoofValue", am.is_spoofed === true ? "Sí" : "No", am.is_spoofed === true);
    setText("speakerSimValue", am.speaker_similarity != null ? am.speaker_similarity.toFixed(2) : "—");
    setText("acousticModelValue", am.acoustic_model_used || "—");

    // Transcripción
    const tr = v.transcription || {};
    setText("transcriptionBox", tr.text || "—");
    const meta = [];
    if (tr.language) meta.push(`Idioma: ${tr.language}`);
    if (tr.duration_seconds != null) meta.push(`Duración: ${tr.duration_seconds.toFixed(2)} s`);
    if (tr.model_size) meta.push(`Modelo: ${tr.model_size}`);
    document.getElementById("transcriptionMeta").textContent = meta.join("  |  ");

    // Modelo OpenRouter
    setText("openrouterModelValue", v.openrouter_model || "—");

    // Color del riesgo
    const riskEl = document.getElementById("riskValue");
    riskEl.className = "result-value risk-badge risk-" + (v.risk_level || "bajo");

    resultsCard.classList.remove("hidden");
    resultsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function setText(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value;
  }

  function setBadge(id, value, isPositive) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = value;
    el.className = "result-value bool-badge " + (isPositive ? "bool-si" : "bool-no");
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorMessage.classList.remove("hidden");
  }
})();
