let datasetLimit = 10;
let evaluationData = null;
let importanceChart = null;

const $ = (id) => document.getElementById(id);
const classShort = ["Setosa", "Versicolor", "Virginica"];
const classFull = ["Iris setosa", "Iris versicolor", "Iris virginica"];

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Tidak dapat mengambil data dari server.");
  return response.json();
}
function badgeClass(name) {
  if (name.includes("versicolor")) return "versicolor";
  if (name.includes("virginica")) return "virginica";
  return "";
}
async function loadOverview() {
  const data = await getJSON("/api/overview");
  $("totalFlowers").textContent = data.total;
  if (data.best_k) {
    $("kValue").value = data.best_k;
    $("kLabel").textContent = data.best_k;
  }
  $("datasetCount").textContent = data.total;
  $("tableCount").textContent = `Menampilkan ${datasetLimit} dari ${data.total} data`;
  $("speciesCards").innerHTML = data.classes.map((c, i) => `
    <article class="species-card"><div class="species-swatch ${i===1?'swatch-versicolor':i===2?'swatch-virginica':'swatch-setosa'}"></div>
    <div><span class="species-index">CLASS 0${i+1}</span><h3>${c.name}</h3><p>${c.count} sampel</p></div></article>`).join("");
}
async function loadDataset() {
  const rows = await getJSON(`/api/dataset?limit=${datasetLimit}`);
  $("datasetBody").innerHTML = rows.map(row => `<tr>
    <td>${row.id}</td><td>${row.sepal_length.toFixed(1)}</td><td>${row.sepal_width.toFixed(1)}</td>
    <td>${row.petal_length.toFixed(1)}</td><td>${row.petal_width.toFixed(1)}</td>
    <td><span class="species-badge ${badgeClass(row.species)}">${row.species}</span></td></tr>`).join("");
  $("tableCount").textContent = `Menampilkan ${rows.length} dari 150 data`;
}
function renderPrediction(data) {
  const knn = data.knn, rf = data.random_forest;
  const maxVote = Math.max(...Object.values(knn.votes));
  const votes = Object.entries(knn.votes).map(([name, count]) => `
    <div class="vote-row"><span class="vote-name">${name.replace("Iris ","")}</span>
    <span class="vote-track"><i style="width:${count/knn.k*100}%"></i></span><span class="vote-count">${count}/${knn.k}</span></div>`).join("");
  const rfVotes = Object.entries(rf.votes).map(([name, count]) => `
    <div class="vote-row">
      <span class="vote-name">${name.replace("Iris ", "")}</span>
      <span class="vote-track">
        <i style="width:${(count / rf.tree_count) * 100}%"></i>
      </span>
      <span class="vote-count">${count}/${rf.tree_count}</span>
    </div>
  `).join("");
  const neighbors = knn.neighbors.map((n, i) => `<div class="neighbor"><b>${n.species.replace("Iris ","")}</b><small>${n.distance}</small></div>`).join("");
  $("resultsPanel").innerHTML = `<div class="prediction-results">
    <div class="result-header"><div><span class="section-kicker">PREDICTION RESULT</span><h3>Hasil klasifikasi</h3><small>Input berhasil dianalisis oleh dua model.</small></div><span class="status-dot"></span></div>
    <div class="result-models">
      <div class="model-result"><span>K-NEAREST NEIGHBOR</span><strong>${knn.prediction}</strong><small>Dengan K = ${knn.k}</small></div>
      <div class="model-result"><span>RANDOM FOREST</span><strong>${rf.prediction}</strong><small>${rf.tree_count} Decision Trees</small></div>
    </div>
    <div class="result-subtitle">Voting tetangga KNN</div>${votes}
    <div class="result-subtitle">Voting Random Forest</div>${rfVotes}
    <div class="result-subtitle">${knn.k} tetangga terdekat · jarak terstandardisasi</div><div class="neighbor-list">${neighbors}</div>
  </div>`;
}
$("predictForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const payload = Object.fromEntries(form.entries());
  payload.k = Number($("kValue").value);
  payload.trees = Number($("treeValue").value);
  const button = $("predictButton");
  button.disabled = true; button.innerHTML = "Menghitung prediksi...";
  try {
    const response = await fetch("/api/predict", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediksi gagal.");
    renderPrediction(result);
  } catch (error) {
    $("resultsPanel").innerHTML = `<p class="error-message">${error.message}</p>`;
  } finally {
    button.disabled = false; button.innerHTML = 'Prediksi jenis bunga <span>→</span>';
  }
});
$("kValue").addEventListener("input", e => $("kLabel").textContent = e.target.value);
$("treeValue").addEventListener("input", e => $("treeLabel").textContent = e.target.value);
$("resetButton").addEventListener("click", () => {
  $("kValue").value=5; $("kLabel").textContent="5"; $("treeValue").value=200; $("treeLabel").textContent="200";
  $("resultsPanel").innerHTML = `<div class="empty-result"><div class="empty-flower">✿</div><span class="section-kicker">YOUR RESULT WILL APPEAR HERE</span><h3>Siapa nama bunga ini?</h3><p>Isi ukuran bunga, lalu jalankan prediksi untuk melihat hasil dari KNN dan Random Forest.</p></div>`;
});
$("showMore").addEventListener("click", async () => {
  datasetLimit = datasetLimit === 10 ? 20 : 10;
  $("showMore").textContent = datasetLimit === 10 ? "Tampilkan 20 data →" : "Tampilkan 10 data ↑";
  await loadDataset();
});
function renderMatrix(matrix) {
  const max = Math.max(...matrix.flat(), 1);
  $("confusionMatrix").innerHTML = matrix.flatMap((row, r) => row.map((value, c) => {
    const opacity = .10 + (value/max)*.72;
    return `<div class="matrix-cell" title="Aktual: ${classFull[r]}, Prediksi: ${classFull[c]}" style="background:rgba(105,157,115,${opacity});${r!==c?'color:#6d776e':''}">${value}</div>`;
  })).join("");
}
function renderScores(modelKey) {
  const model = evaluationData[modelKey];
  $("scoreBody").innerHTML = classFull.map((name, i) => `<tr><td>${name}</td><td>${model.precision[i].toFixed(3)}</td><td>${model.recall[i].toFixed(3)}</td><td>${model.f1[i].toFixed(3)}</td></tr>`).join("");
}
function renderImportance(items) {
  if (importanceChart) importanceChart.destroy();
  const ordered = [...items].reverse();
  importanceChart = new Chart($("importanceChart"), {
    type:"bar",
    data:{labels:ordered.map(x=>x.feature),datasets:[{data:ordered.map(x=>x.value),backgroundColor:["#c8d9c8","#a9c5aa","#82a987","#527e64"],borderRadius:5,barThickness:19}]},
    options:{indexAxis:"y",responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{callbacks:{label:c=>` Importance: ${(c.raw*100).toFixed(1)}%`}}},scales:{x:{beginAtZero:true,grid:{color:"#edf1eb"},ticks:{font:{size:9}}},y:{grid:{display:false},ticks:{font:{size:10}}}}}
  });
}
async function loadEvaluation() {
  evaluationData = await getJSON("/api/evaluation");
  $("knnAccuracy").textContent = `${(evaluationData.knn.accuracy*100).toFixed(1)}%`;
  $("rfAccuracy").textContent = `${(evaluationData.random_forest.accuracy*100).toFixed(1)}%`;
  $("knnTrack").style.width = `${evaluationData.knn.accuracy*100}%`;
  $("rfTrack").style.width = `${evaluationData.random_forest.accuracy*100}%`;
  renderMatrix(evaluationData.knn.confusion_matrix);
  renderScores("knn");
  renderImportance(evaluationData.feature_importance);
}
$("matrixModel").addEventListener("change", e => renderMatrix(evaluationData[e.target.value].confusion_matrix));
$("scoreModel").addEventListener("change", e => renderScores(e.target.value));
$("menuToggle").addEventListener("click", () => $("nav").classList.toggle("open"));
document.querySelectorAll(".nav-link").forEach(link => link.addEventListener("click", () => $("nav").classList.remove("open")));

Promise.all([loadOverview(), loadDataset(), loadEvaluation()]).catch(err => console.error(err));
