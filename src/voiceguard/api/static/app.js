(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropzoneText = document.getElementById("dropzoneText");
  const fileName = document.getElementById("fileName");
  const fileError = document.getElementById("fileError");
  const previewContainer = document.getElementById("previewContainer");
  const audioPreview = document.getElementById("audioPreview");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const statusText = document.getElementById("statusText");
  const resultsCard = document.getElementById("resultsCard");
  const errorMessage = document.getElementById("errorMessage");

  const ALLOWED_TYPES = ["audio/wav", "audio/mpeg", "audio/ogg", "audio/mp4", "video/mp4"];
  const ALLOWED_EXTENSIONS = /\.(wav|mp3|ogg|m4a)$/i;

  let selectedFile = null;

  // ------------------------------------------------------------------ #
  // Helpers
  // ------------------------------------------------------------------ #
  function log(msg) {
    console.log("[VoiceGuard-UI] " + msg);
  }

  function showFileError(msg) {
    fileError.textContent = msg;
    fileError.classList.remove("hidden");
    log("ERROR: " + msg);
  }

  function hideFileError() {
    fileError.classList.add("hidden");
    fileError.textContent = "";
  }

  function showAppError(msg) {
    errorMessage.textContent = msg;
    errorMessage.classList.remove("hidden");
    log("ERROR: " + msg);
  }

  function hideAppError() {
    errorMessage.classList.add("hidden");
    errorMessage.textContent = "";
  }

  function resetState() {
    selectedFile = null;
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analizar audio";
    statusText.textContent = "";
    fileName.textContent = "Ningún archivo seleccionado";
    fileName.style.color = "var(--muted)";
    dropzoneText.textContent = "Seleccionar archivo de audio";
    previewContainer.classList.add("hidden");
    audioPreview.src = "";
    resultsCard.classList.add("hidden");
    hideFileError();
    hideAppError();
  }

  function isFileValid(file) {
    const byType = ALLOWED_TYPES.includes(file.type);
    const byExt = ALLOWED_EXTENSIONS.test(file.name);
    log("Validando archivo: " + file.name + " (type=" + (file.type || "desconocido") + ", extMatch=" + byExt + ")");
    return byType || byExt;
  }

  function handleFile(file) {
    if (!file) {
      log("handleFile: archivo nulo");
      return;
    }

    hideFileError();
    hideAppError();

    if (!isFileValid(file)) {
      showFileError('Formato no soportado: "' + file.name + '". Usa .wav, .mp3, .ogg o .m4a');
      resetState();
      return;
    }

    selectedFile = file;

    dropzoneText.textContent = "Archivo seleccionado";
    fileName.textContent = file.name;
    fileName.style.color = "var(--text)";
    analyzeBtn.disabled = false;
    statusText.textContent = "Archivo listo: " + file.name + " (" + (file.size / 1024).toFixed(1) + " KB)";
    log("Archivo seleccionado: " + file.name + " (" + file.size + " bytes, type=" + file.type + ")");

    const url = URL.createObjectURL(file);
    audioPreview.src = url;
    previewContainer.classList.remove("hidden");

    // Manejo de advertencia/error del reproductor de audio
    audioPreview.onerror = () => {
      showFileError("El navegador no puede reproducir este formato de audio. El archivo se enviará igualmente para su análisis.");
      log("Advertencia: el reproductor de audio no pudo cargar el archivo");
    };

    resultsCard.classList.add("hidden");
  }

  // ------------------------------------------------------------------ #
  // Input file (clic)
  // ------------------------------------------------------------------ #
  dropzone.addEventListener("click", (e) => {
    // Evitar abrir el selector si se hizo clic en un enlace o botón dentro del dropzone
    if (e.target.tagName === "A" || e.target.tagName === "BUTTON") return;
    log("Clic en zona de carga, abriendo selector de archivos");
    fileInput.click();
  });

  fileInput.addEventListener("change", (e) => {
    const files = e.target.files;
    if (files && files.length) {
      log("Cambio en input file: " + files[0].name);
      handleFile(files[0]);
    }
  });

  // Soporte para teclado (Enter/Espacio en el dropzone)
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  // ------------------------------------------------------------------ #
  // Drag & drop
  // ------------------------------------------------------------------ #
  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
      dropzoneText.textContent = "Suelta el archivo aqu\u00ed";
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
      if (evt === "dragleave") {
        dropzoneText.textContent = selectedFile ? "Archivo seleccionado" : "Seleccionar archivo de audio";
      }
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    log("Drop detectado: " + files.length + " archivo(s)");
    if (files.length) {
      handleFile(files[0]);
    }
    // Restaurar texto del dropzone despu\u00e9s de un breve delay
    setTimeout(() => {
      if (!selectedFile) {
        dropzoneText.textContent = "Seleccionar archivo de audio";
      }
    }, 500);
  });

  // ------------------------------------------------------------------ #
  // Analizar
  // ------------------------------------------------------------------ #
  analyzeBtn.addEventListener("click", async () => {
    if (!selectedFile) {
      log("Intento de an\u00e1lisis sin archivo seleccionado");
      return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analizando...";
    statusText.textContent = "Enviando al servidor...";
    resultsCard.classList.add("hidden");
    hideAppError();

    const formData = new FormData();
    formData.append("file", selectedFile);

    const speakerId = document.getElementById("speakerId").value.trim();
    if (speakerId) {
      formData.append("speaker_id", speakerId);
      log("speaker_id incluido: " + speakerId);
    }

    const refEmbedding = document.getElementById("referenceEmbedding").value.trim();
    if (refEmbedding) {
      formData.append("reference_embedding", refEmbedding);
      log("reference_embedding incluido");
    }

    try {
      log("Enviando POST /v1/forensics/analyze con archivo: " + selectedFile.name);
      const resp = await fetch("/v1/forensics/analyze", {
        method: "POST",
        body: formData,
      });

      const responseText = await resp.text();
      log("Respuesta del servidor: status=" + resp.status);

      if (!resp.ok) {
        let detail = resp.statusText;
        try {
          const parsed = JSON.parse(responseText);
          detail = parsed.detail || detail;
        } catch (_) {
          detail = responseText || detail;
        }
        throw new Error("Error " + resp.status + ": " + detail);
      }

      const verdict = JSON.parse(responseText);
      log("Veredicto recibido:", verdict);
      renderVerdict(verdict);
      statusText.textContent = "An\u00e1lisis completado.";
    } catch (err) {
      showAppError(err.message);
      statusText.textContent = "";
      log("Error en an\u00e1lisis: " + err.message);
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analizar audio";
    }
  });

  // ------------------------------------------------------------------ #
  // Renderizado del veredicto (defensivo ante campos opcionales/nulos)
  // ------------------------------------------------------------------ #
  function renderVerdict(v) {
    try {
      if (!v || typeof v !== "object") {
        throw new Error("El veredicto recibido no es un objeto válido");
      }

      // Campos principales
      setText("riskValue", v.risk_level || "\u2014");
      setBadge("isVishingValue", v.is_vishing === true ? "S\u00ed" : "No", v.is_vishing === true);
      setText("confidenceValue", v.confidence_score != null ? (v.confidence_score * 100).toFixed(1) + "%" : "\u2014");
      setText("audioIdValue", v.audio_id || "\u2014");

      // Métricas acústicas (defensivo)
      const am = (v.acoustic_metrics && typeof v.acoustic_metrics === "object") ? v.acoustic_metrics : {};
      setText("spoofValue", am.spoof_probability != null ? (am.spoof_probability * 100).toFixed(1) + "%" : "\u2014");
      setBadge("isSpoofValue", am.is_spoofed === true ? "S\u00ed" : "No", am.is_spoofed === true);
      setText("speakerSimValue", am.speaker_similarity != null ? am.speaker_similarity.toFixed(2) : "\u2014");
      setText("acousticModelValue", am.acoustic_model_used || "\u2014");

      // Transcripción (defensiva)
      const tr = (v.transcription && typeof v.transcription === "object") ? v.transcription : {};
      setText("transcriptionBox", tr.text || "\u2014");
      const meta = [];
      if (tr.language) meta.push("Idioma: " + tr.language);
      if (tr.duration_seconds != null) meta.push("Duraci\u00f3n: " + tr.duration_seconds.toFixed(2) + " s");
      if (tr.model_size) meta.push("Modelo: " + tr.model_size);
      const transcriptionMetaEl = document.getElementById("transcriptionMeta");
      if (transcriptionMetaEl) transcriptionMetaEl.textContent = meta.join("  |  ");

      // Modelo OpenRouter
      setText("openrouterModelValue", v.openrouter_model || "\u2014");

      // Color del riesgo
      const riskEl = document.getElementById("riskValue");
      if (riskEl) {
        riskEl.className = "result-value risk-badge risk-" + (v.risk_level || "bajo");
      }

      // Mostrar el bloque de resultados
      resultsCard.classList.remove("hidden");
      resultsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      log("Bloque de resultados mostrado correctamente");
    } catch (err) {
      showAppError("Error renderizando el veredicto: " + err.message);
      log("ERROR en renderVerdict: " + err.message);
      // Forzar visibilidad aunque falle el renderizado parcial
      resultsCard.classList.remove("hidden");
    }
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

  // Inicializar estado limpio al cargar
  resetState();
})();
