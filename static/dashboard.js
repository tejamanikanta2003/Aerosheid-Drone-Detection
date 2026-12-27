const observations = [];

function formatPercent(value) {
  return Number.isFinite(Number(value)) ? `${Math.round(Number(value) * 100)}%` : "—";
}

function renderObservation(item) {
  observations.unshift(item);
  observations.splice(100);
  const trackCount = new Set(observations.map((row) => row.track_id)).size;
  document.querySelector("#track-count").textContent = trackCount;
  document.querySelector("#high-count").textContent = observations.filter((row) => row.threat_level === "high").length;
  document.querySelector("#geofence-status").textContent = item.inside_geofence ? "INTRUSION" : "MONITORING";
  const tbody = document.querySelector("#detections");
  tbody.innerHTML = observations.map((row) => {
    const labels = row.detections.map((d) => `${d.classification || d.label}${d.model_id && d.model_id !== "unknown" ? ` · ${d.model_id}` : ""}`).join(", ") || "No visual detection";
    const zone = row.inside_geofence ? "Inside geofence" : "Outside geofence";
    const position = row.position?.latitude !== undefined ? `${Number(row.position.latitude).toFixed(4)}, ${Number(row.position.longitude).toFixed(4)}` : "Position unavailable";
    const behavior = row.behavior?.anomalous ? "Anomalous" : "Nominal";
    const sensors = `RF ${formatPercent(row.sensors.rf_signal_strength)} · RADAR ${formatPercent(row.sensors.radar_confidence)} · ADS-B ${row.sensors.adsb_present === true ? "Present" : row.sensors.adsb_present === false ? "Missing" : "—"}`;
    return `<tr><td>${escapeHtml(row.track_id)}</td><td>${escapeHtml(labels)}</td><td>${behavior}</td><td>${position}<small>${zone}</small></td><td>${sensors}</td><td><span class="threat ${row.threat_level}">${row.threat_level.toUpperCase()} · ${row.threat_score}</span></td></tr>`;
  }).join("");
  document.querySelector("#alert-count").textContent = `${observations.filter((row) => row.threat_level !== "low").length} ALERTS`;
  const alerts = observations.filter((row) => row.threat_level !== "low");
  document.querySelector("#alerts").innerHTML = alerts.length
    ? alerts.slice(0, 5).map((row) => `<div class="alert ${row.threat_level}"><span class="alert-icon">!</span><div><b>${row.threat_level.toUpperCase()} THREAT · ${escapeHtml(row.track_id)}</b><p>Score ${row.threat_score} · ${row.behavior.anomalous ? "Anomalous flight behavior" : "Drone detected"}${row.inside_geofence ? " · Geofence intrusion" : ""}</p></div></div>`).join("")
    : '<div class="alerts-empty">No active threats. Airspace is being monitored.</div>';
  const point = document.createElement("span");
  point.className = `radar-point ${rowClass(item.threat_level)}`;
  const position = item.position || {};
  if (Number.isFinite(Number(position.latitude)) && Number.isFinite(Number(position.longitude))) {
    point.style.left = `${Math.max(5, Math.min(95, 50 + (Number(position.longitude) + 122.37) * 1700))}%`;
    point.style.top = `${Math.max(5, Math.min(95, 50 - (Number(position.latitude) - 37.635) * 2200))}%`;
  } else {
    const offset = observations.length % 8;
    point.style.left = `${50 + ((offset * 13) % 38) - 19}%`;
    point.style.top = `${50 + ((offset * 17) % 38) - 19}%`;
  }
  document.querySelector("#radar-points").append(point);
  while (document.querySelector("#radar-points").children.length > 24) {
    document.querySelector("#radar-points").firstElementChild.remove();
  }
}

function rowClass(level) {
  return level === "high" ? "high" : level === "medium" ? "medium" : "low";
}

function escapeHtml(value) {
  const node = document.createElement("span");
  node.textContent = String(value);
  return node.innerHTML;
}

async function runDemo() {
  const button = document.querySelector("#demo-button");
  button.disabled = true;
  try {
    const response = await fetch("/api/observations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        track_id: `DR-${Math.floor(1000 + Math.random() * 9000)}`,
        position: { latitude: 37.635, longitude: -122.37 },
        speed_mps: 31,
        heading_variation_deg: 47,
        rf_signal_strength: 0.91,
        radar_confidence: 0.88,
        zone_dwell_seconds: 210,
        adsb_present: false,
        adsb_match: false,
        detections: [{ label: "drone", confidence: 0.94, source: "rgb", model_id: "demo" }]
      })
    });
    if (!response.ok) throw new Error((await response.json()).error || "Request failed");
    if (!window.io) renderObservation(await response.json());
  } catch (error) {
    window.alert(`Could not submit demo observation: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

document.querySelector("#demo-button").addEventListener("click", runDemo);
if (window.io) {
  window.io().on("observation", renderObservation);
}
