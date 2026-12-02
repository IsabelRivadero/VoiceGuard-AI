(() => {
  // ------------------------------------------------------------------ #
  // Referencias DOM
  // ------------------------------------------------------------------ #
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

  // Grabación
  const recordBtn = document.getElementById("recordBtn");
  const stopRecordBtn = document.getElementById("stopRecordBtn");
  const saveRecordBtn = document.getElementById("saveRecordBtn");
  const recordStatus = document.getElementById("recordStatus");
  const recordPreviewContainer = document.getElementById("recordPreviewContainer");
  const recordPreview = document.getElementById("recordPreview");
  const recordError = document.getElementById("recordError");

  // Variaciones
  const variationsCard = document.getElementById("variationsCard");
  const variationKinds = document.getElementById("variationKinds");
  const generateVariationsBtn = document.getElementById("generateVariationsBtn");
  const variationStatus = document.getElementById("variationStatus");
  const variationsList = document.getElementById("variationsList");
  const variationError = document.getElementById("variationError");

  const ALLOWED_TYPES = ["audio/wav", "audio/mpeg", "audio/ogg", "audio/mp4", "video/mp4"];
  const ALLOWED_EXTENSIONS = /\.(wav|mp3|ogg|m4a)$/i;

  let selectedFile = null;           // File del input o grabación
  let mediaRecorder = null;          // Instancia MediaRecorder
  let audioChunks = [];              // Fragmentos de audio grabado
  let recordingUrl = null;           // URL del objeto de grabación
  let currentVariations = [];        // Lista de variaciones generadas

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

  function showRecordError(msg) {
    recordError.textContent = msg;
    recordError.classList.remove("hidden");
    log("ERROR: " + msg);
  }

  function hideRecordError() {
    recordError.classList.add("hidden");
    recordError.textContent = "";
  }

  function showVariationError(msg) {
    variationError.textContent = msg;
    variationError.classList.remove("hidden");
    log("ERROR: " + msg);
  }

  function hideVariationError() {
    variationError.classList.add("hidden");
    variationError.textContent = "";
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
    hideRecordError();
    hideVariationError();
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
    setTimeout(() => {
      if (!selectedFile) {
        dropzoneText.textContent = "Seleccionar archivo de audio";
      }
    }, 500);
  });

  // ------------------------------------------------------------------ #
  // Grabación con MediaRecorder
  // ------------------------------------------------------------------ #
  async function initRecording() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorder = new MediaRecorder(stream, { mimeType: "audio/webm" });
      audioChunks = [];

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunks.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(audioChunks, { type: "audio/webm" });
        recordingUrl = URL.createObjectURL(blob);
        recordPreview.src = recordingUrl;
        recordPreviewContainer.classList.remove("hidden");
        saveRecordBtn.disabled = false;
        recordStatus.textContent = "Grabaci\u00f3n lista. Puedes reproducirla o guardarla.";
        log("Grabaci\u00f3n detenida, tama\u00f1o: " + blob.size + " bytes");
        // Liberar pistas del micr\u00f3fono
        stream.getTracks().forEach((track) => track.stop());
      };

      recordBtn.disabled = false;
      recordStatus.textContent = "Micr\u00f3fono listo. Haz clic en Iniciar grabaci\u00f3n.";
      log("MediaRecorder inicializado correctamente");
    } catch (err) {
      showRecordError("No se pudo acceder al micr\u00f3fono: " + err.message);
      log("Error iniciando grabaci\u00f3n: " + err.message);
      recordBtn.disabled = true;
    }
  }

  recordBtn.addEventListener("click", () => {
    if (!mediaRecorder) {
      showRecordError("MediaRecorder no inicializado.");
      return;
    }
    audioChunks = [];
    mediaRecorder.start();
    recordBtn.disabled = true;
    stopRecordBtn.disabled = false;
    saveRecordBtn.disabled = true;
    recordStatus.textContent = "Grabando... habla ahora.";
    recordPreviewContainer.classList.add("hidden");
    if (recordingUrl) {
      URL.revokeObjectURL(recordingUrl);
      recordingUrl = null;
    }
    recordPreview.src = "";
    hideRecordError();
    log("Grabaci\u00f3n iniciada");
  });

  stopRecordBtn.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    recordBtn.disabled = false;
    stopRecordBtn.disabled = true;
  });

  saveRecordBtn.addEventListener("click", async () => {
    if (!recordingUrl) {
      showRecordError("No hay grabaci\u00f3n para guardar.");
      return;
    }

    saveRecordBtn.disabled = true;
    saveRecordBtn.textContent = "Guardando...";
    recordStatus.textContent = "Enviando grabaci\u00f3n al servidor...";
    hideRecordError();

    try {
      const resp = await fetch(recordingUrl);
      const blob = await resp.blob();
      const file = new File([blob], "grabacion.webm", { type: "audio/webm" });

      const formData = new FormData();
      formData.append("file", file);

      const resp2 = await fetch("/v1/recordings/save", {
        method: "POST",
        body: formData,
      });

      const responseText = await resp2.text();
      if (!resp2.ok) {
        let detail = resp2.statusText;
        try {
          const parsed = JSON.parse(responseText);
          detail = parsed.detail || detail;
        } catch (_) {
          detail = responseText || detail;
        }
        throw new Error("Error " + resp2.status + ": " + detail);
      }

      const info = JSON.parse(responseText);
      log("Grabaci\u00f3n guardada:", info);

      // Crear un File sintético desde el WAV guardado para análisis
      const wavUrl = "/v1/recordings/" + encodeURIComponent(info.filename);
      const wavResp = await fetch(wavUrl);
      const wavBlob = await wavResp.blob();
      selectedFile = new File([wavBlob], info.filename, { type: "audio/wav" });

      dropzoneText.textContent = "Grabaci\u00f3n guardada";
      fileName.textContent = info.filename;
      fileName.style.color = "var(--text)";
      analyzeBtn.disabled = false;
      statusText.textContent = "Grabaci\u00f3n guardada y lista para analizar: " + info.filename;
      recordStatus.textContent = "Grabaci\u00f3n guardada en: " + info.relative_path;

      variationsCard.classList.remove("hidden");
      generateVariationsBtn.disabled = false;
      variationStatus.textContent = "Lista para generar variaciones de esta grabaci\u00f3n.";

      resultsCard.classList.add("hidden");
    } catch (err) {
      showRecordError(err.message);
      log("Error guardando grabaci\u00f3n: " + err.message);
    } finally {
      saveRecordBtn.disabled = false;
      saveRecordBtn.textContent = "💾 Guardar y analizar";
    }
  });

  // Inicializar grabaci\u00f3n al cargar la p\u00e1gina
  initRecording();

  // ------------------------------------------------------------------ #
  // Analizar archivo seleccionado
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
  // Generar variaciones
  // ------------------------------------------------------------------ #
  generateVariationsBtn.addEventListener("click", async () => {
    if (!selectedFile) {
      showVariationError("No hay archivo seleccionado para generar variaciones.");
      return;
    }

    generateVariationsBtn.disabled = true;
    generateVariationsBtn.textContent = "Generando...";
    variationStatus.textContent = "Generando variaciones...";
    variationsList.innerHTML = "";
    hideVariationError();

    const selectedKinds = Array.from(variationKinds.selectedOptions).map((o) => o.value);
    const kindsParam = selectedKinds.length > 0 ? selectedKinds.join(",") : null;

    const formData = new FormData();
    formData.append("file", selectedFile);
    if (kindsParam) {
      formData.append("kinds", kindsParam);
    }

    try {
      const resp = await fetch("/v1/variations/generate", {
        method: "POST",
        body: formData,
      });

      const responseText = await resp.text();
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

      const data = JSON.parse(responseText);
      currentVariations = data.variations || [];
      log("Variaciones generadas:", currentVariations);

      variationStatus.textContent = "Se generaron " + currentVariations.length + " variaci\u00f3n(es).";
      renderVariationsList(currentVariations);

    } catch (err) {
      showVariationError(err.message);
      log("Error generando variaciones: " + err.message);
    } finally {
      generateVariationsBtn.disabled = false;
      generateVariationsBtn.textContent = "🔄 Generar variaciones";
    }
  });

  function renderVariationsList(variations) {
    variationsList.innerHTML = "";

    if (!variations || variations.length === 0) {
      variationsList.innerHTML = "<p style='color:var(--muted);'>No se generaron variaciones.</p>";
      return;
    }

    variations.forEach((v) => {
      const item = document.createElement("div");
      item.className = "result-item";
      item.style.marginBottom = "0.75rem";
      item.style.padding = "0.75rem";

      const audioUrl = "/v1/variations/" + v.variation_id + "/file";

      item.innerHTML =
        "<div style='display:flex; flex-direction:column; gap:0.5rem;'>" +
        "<div style='display:flex; justify-content:space-between; align-items:center;'>" +
        "<strong>" + v.variation_id + "</strong>" +
        "<span style='font-size:0.8rem; color:var(--muted);'>" + v.kind + "</span>" +
        "</div>" +
        "<div style='font-size:0.875rem; color:var(--muted);'>" + v.description + "</div>" +
        "<audio controls src='" + audioUrl + "' style='width:100%; margin:0.25rem 0;'></audio>" +
        "<div style='font-size:0.85rem; color:var(--muted);'>SR: " + v.sample_rate + " Hz  |  Duraci\u00f3n: " + v.duration_sec + " s</div>" +
        "<button type='button' class='btn btn-secondary analyze-variation-btn' data-variation-id='" + v.variation_id + "' style='width:auto; margin-top:0.5rem;'>Analizar esta variaci\u00f3n</button>" +
        "</div>";

      variationsList.appendChild(item);
    });

    // Asignar eventos a los botones de analizar variaci\u00f3n
    variationsList.querySelectorAll(".analyze-variation-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const vid = btn.getAttribute("data-variation-id");
        analyzeVariationById(vid);
      });
    });
  }

  async function analyzeVariationById(variationId) {
    const v = currentVariations.find((x) => x.variation_id === variationId);
    if (!v) {
      showVariationError("Variaci\u00f3n no encontrada: " + variationId);
      return;
    }

    const audioUrl = "/v1/variations/" + variationId + "/file";

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analizando variaci\u00f3n...";
    statusText.textContent = "Analizando: " + v.variation_id;
    resultsCard.classList.add("hidden");
    hideAppError();

    try {
      const resp = await fetch(audioUrl);
      const blob = await resp.blob();
      const file = new File([blob], v.variation_id + ".wav", { type: "audio/wav" });

      const formData = new FormData();
      formData.append("file", file);

      const resp2 = await fetch("/v1/forensics/analyze", {
        method: "POST",
        body: formData,
      });

      const responseText = await resp2.text();
      if (!resp2.ok) {
        let detail = resp2.statusText;
        try {
          const parsed = JSON.parse(responseText);
          detail = parsed.detail || detail;
        } catch (_) {
          detail = responseText || detail;
        }
        throw new Error("Error " + resp2.status + ": " + detail);
      }

      const verdict = JSON.parse(responseText);
      log("Veredicto de variaci\u00f3n recibido:", verdict);
      renderVerdict(verdict);
      statusText.textContent = "An\u00e1lisis de variaci\u00f3n completado: " + v.variation_id;
    } catch (err) {
      showAppError(err.message);
      log("Error analizando variaci\u00f3n: " + err.message);
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.textContent = "Analizar audio";
    }
  }

  // ------------------------------------------------------------------ #
  // Renderizado del veredicto (defensivo ante campos opcionales/nulos)
  // ------------------------------------------------------------------ #
  function renderVerdict(v) {
    try {
      if (!v || typeof v !== "object") {
        throw new Error("El veredicto recibido no es un objeto v\u00e1lido");
      }

      setText("riskValue", v.risk_level || "\u2014");
      setBadge("isVishingValue", v.is_vishing === true ? "S\u00ed" : "No", v.is_vishing === true);
      setText("confidenceValue", v.confidence_score != null ? (v.confidence_score * 100).toFixed(1) + "%" : "\u2014");
      setText("audioIdValue", v.audio_id || "\u2014");

      const am = (v.acoustic_metrics && typeof v.acoustic_metrics === "object") ? v.acoustic_metrics : {};
      setText("spoofValue", am.spoof_probability != null ? (am.spoof_probability * 100).toFixed(1) + "%" : "\u2014");
      setBadge("isSpoofValue", am.is_spoofed === true ? "S\u00ed" : "No", am.is_spoofed === true);
      setText("speakerSimValue", am.speaker_similarity != null ? am.speaker_similarity.toFixed(2) : "\u2014");
      setText("acousticModelValue", am.acoustic_model_used || "\u2014");

      const tr = (v.transcription && typeof v.transcription === "object") ? v.transcription : {};
      setText("transcriptionBox", tr.text || "\u2014");
      const meta = [];
      if (tr.language) meta.push("Idioma: " + tr.language);
      if (tr.duration_seconds != null) meta.push("Duraci\u00f3n: " + tr.duration_seconds.toFixed(2) + " s");
      if (tr.model_size) meta.push("Modelo: " + tr.model_size);
      const transcriptionMetaEl = document.getElementById("transcriptionMeta");
      if (transcriptionMetaEl) transcriptionMetaEl.textContent = meta.join("  |  ");

      setText("openrouterModelValue", v.openrouter_model || "\u2014");

      const riskEl = document.getElementById("riskValue");
      if (riskEl) {
        riskEl.className = "result-value risk-badge risk-" + (v.risk_level || "bajo");
      }

      resultsCard.classList.remove("hidden");
      resultsCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      log("Bloque de resultados mostrado correctamente");
    } catch (err) {
      showAppError("Error renderizando el veredicto: " + err.message);
      log("ERROR en renderVerdict: " + err.message);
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
