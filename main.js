'use strict';

let fileOrig = null;
let recordedFiles = [];
let batchSummary = []; 
let batchReferencePeakIndex = null;
let currentSampleRate = 96000;
let originalBitDepth = "32f";

let previewCache = []; 
let referenceCache = null; 

const logElement = document.getElementById('log');
const scanBtn = document.getElementById('scanBtn');
const processBtn = document.getElementById('processBtn');
const csvBtn = document.getElementById('csvBtn');
const resultTableBody = document.getElementById('resultTableBody');
const viewFileSelect = document.getElementById('viewFileSelect');
const viewChannelSelect = document.getElementById('viewChannelSelect');

function updateLog(msg) {
    logElement.textContent += `\n[${new Date().toLocaleTimeString()}] ${msg}\n`;
    logElement.scrollTop = logElement.scrollHeight;
}

const forceUIUpdate = async () => new Promise(r => requestAnimationFrame(() => setTimeout(r, 10)));

function toDb(linear) {
    if (linear <= 0) return -144;
    return (20 * Math.log10(linear)).toFixed(2);
}

// --- メモリ節約用キャッシュ生成（高解像度 16384ポイント版） ---
function createWaveformCache(data, points = 16384) {
    const step = Math.max(1, data.length / points);
    const cache = new Float32Array(points * 2);
    for (let i = 0; i < points; i++) {
        let min = 0, max = 0;
        const startIdx = Math.floor(i * step);
        const endIdx = Math.floor((i + 1) * step);
        for (let j = startIdx; j < endIdx && j < data.length; j++) {
            if (data[j] > max) max = data[j];
            if (data[j] < min) min = data[j];
        }
        cache[i * 2] = min;
        cache[i * 2 + 1] = max;
    }
    return cache;
}

function setupDropZone(id, inputId, displayNameId, type) {
    const zone = document.getElementById(id);
    const input = document.getElementById(inputId);
    const display = document.getElementById(displayNameId);
    zone.addEventListener('click', e => { if (e.target !== input) input.click(); });
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => {
        e.preventDefault();
        zone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    input.addEventListener('change', () => handleFiles(input.files));

    function handleFiles(files) {
        if (files.length > 0) {
            if (type === 'orig') {
                fileOrig = files[0];
                display.textContent = `選択済: ${fileOrig.name}`;
                updateLog(`再生音源受理: ${fileOrig.name}`);
            } else {
                recordedFiles = Array.from(files).filter(f => f.name.toLowerCase().endsWith('.wav'));
                display.textContent = `${recordedFiles.length} ファイル受理`;
                updateLog(`録音音源を ${recordedFiles.length} ファイル受理しました。`);
                batchReferencePeakIndex = null;
                referenceCache = null; 
            }
            display.style.color = "#1a73e8";
            input.value = ''; 
        }
    }
}
setupDropZone('dropZoneOrig', 'originalFile', 'nameOrig', 'orig');
setupDropZone('dropZoneRec', 'recordedFile', 'nameRec', 'rec');

function computeIR(origData, recData) {
    const N = origData.length;
    let f;
    try { f = (typeof FFT === 'function') ? new FFT(N) : new FFT.complex(N); } catch(e) {}
    const fftM = f.fft || f.transform || f.forward;
    const ifftM = f.ifft || f.inverseTransform || f.inverse;
    const Xf = new Float64Array(N * 2), Yf = new Float64Array(N * 2), xComp = new Float64Array(N * 2), yComp = new Float64Array(N * 2);
    for (let i = 0; i < N; i++) { xComp[i * 2] = origData[i]; yComp[i * 2] = recData[i]; }
    fftM.call(f, Xf, xComp); fftM.call(f, Yf, yComp);
    const Hf = new Float64Array(N * 2);
    for (let i = 0; i < Xf.length; i += 2) {
        const d = Xf[i]**2 + Xf[i+1]**2 + 1e-12;
        Hf[i] = (Yf[i] * Xf[i] + Yf[i+1] * Xf[i+1]) / d;
        Hf[i+1] = (Yf[i+1] * Xf[i] - Yf[i] * Xf[i+1]) / d;
    }
    const irC = new Float64Array(N * 2);
    ifftM.call(f, irC, Hf);
    const res = new Float32Array(N);
    for (let i = 0; i < N; i++) res[i] = irC[i * 2];
    return res;
}

async function analyzeSingleFile(fileRec, L, playbacks, statusText) {
    const wavO = new wavefile.WaveFile(new Uint8Array(await fileOrig.arrayBuffer()));
    const wavR = new wavefile.WaveFile(new Uint8Array(await fileRec.arrayBuffer()));
    currentSampleRate = wavO.fmt.sampleRate;
    originalBitDepth = wavO.bitDepth;
    let bitScale = originalBitDepth === '16' ? 32768 : originalBitDepth === '24' ? 8388608 : originalBitDepth === '32' ? 2147483648 : 1;

    const rawSamplesO = (wavO.fmt.numChannels > 1) ? wavO.getSamples(false)[0] : wavO.getSamples(false);
    const finalO = new Float32Array(L);
    for (let i = 0; i < L; i++) finalO[i] = (rawSamplesO[i] || 0) / bitScale;
    if (!referenceCache) referenceCache = createWaveformCache(finalO);

    const numChannels = wavR.fmt.numChannels;
    const allRawSamplesR = (numChannels > 1) ? wavR.getSamples(false) : [wavR.getSamples(false)];
    
    // ★追加: 1ch目のデータ長をチェックし、足りない場合は警告を出す
    const sampleLength = allRawSamplesR[0].length;
    const availableCycles = Math.floor(sampleLength / L);
    if (availableCycles < playbacks) {
        if (availableCycles === 0) {
            updateLog(`❌ エラー: ${fileRec.name} は短すぎます（1サイクル分に満たないため無音として処理されます）。`);
        } else {
            updateLog(`⚠️ 警告: ${fileRec.name} は長さが足りないため、再生回数を ${playbacks}回 から ${availableCycles}回 に切り下げて処理します。`);
        }
    }

    const rawIRs = [], recCaches = [];

    for (let ch = 0; ch < numChannels; ch++) {
        statusText.textContent = `解析中... (Ch ${ch + 1}/${numChannels})`;
        await forceUIUpdate();
        
        const dR = allRawSamplesR[ch];
        const finalR = new Float32Array(L);
        // 先ほど計算した availableCycles をそのまま使用
        const actual = Math.min(playbacks, availableCycles);
        
        if (actual > 1) {
            for (let i = 0; i < L; i++) {
                let sum = 0; 
                // 1サイクル目を捨て、2回目以降を足し合わせる
                for (let j = 1; j < actual; j++) sum += dR[j * L + i] || 0;
                finalR[i] = sum / ((actual - 1) * bitScale);
            }
        } else { 
            // 足りない場合は先頭1サイクルをそのまま使用
            for (let i = 0; i < L; i++) finalR[i] = (dR[i] || 0) / bitScale; 
        }
        
        recCaches.push(createWaveformCache(finalR));
        rawIRs.push(computeIR(finalO, finalR));
    }
    return { rawIRs, numChannels, recCaches };
}

scanBtn.addEventListener('click', async () => {
    if (!fileOrig || recordedFiles.length === 0) return alert("ファイルを選択してください");
    const L = Math.pow(2, parseInt(document.getElementById('orderInput').value)), playbacks = parseInt(document.getElementById('playbackCount').value), statusText = document.getElementById('infoStatus');
    scanBtn.disabled = processBtn.disabled = true; statusText.textContent = "スキャン中...";
    let maxV = 0, peakIdx = 0;
    try {
        for (let fIdx = 0; fIdx < recordedFiles.length; fIdx++) {
            const { rawIRs } = await analyzeSingleFile(recordedFiles[fIdx], L, playbacks, statusText);
            rawIRs.forEach(ir => ir.forEach((v, idx) => { if (Math.abs(v) > maxV) { maxV = Math.abs(v); peakIdx = idx; } }));
            updateLog(`スキャン完了: ${recordedFiles[fIdx].name}`);
        }
        if (maxV > 0) {
            batchReferencePeakIndex = peakIdx;
            const sug = 0.9 / maxV;
            document.getElementById('gainInput').value = sug.toFixed(6);
            document.querySelector('input[name="gainMode"][value="manual"]').checked = true;
        }
        statusText.textContent = "スキャン完了";
    } catch(e) { updateLog("エラー: " + e.message); } finally { scanBtn.disabled = processBtn.disabled = false; }
});

processBtn.addEventListener('click', async () => {
    if (!fileOrig || recordedFiles.length === 0) return alert("ファイルを選択してください");
    const L = Math.pow(2, parseInt(document.getElementById('orderInput').value)), playbacks = parseInt(document.getElementById('playbackCount').value), shiftMs = parseFloat(document.getElementById('shiftInput').value) || 0, statusText = document.getElementById('infoStatus'), gain = parseFloat(document.getElementById('gainInput').value) || 0.9;
    scanBtn.disabled = processBtn.disabled = true; csvBtn.style.display = "none"; resultTableBody.innerHTML = ''; batchSummary = []; previewCache = [];

    try {
        let refPeak = batchReferencePeakIndex;
        const targetIdx = Math.floor(currentSampleRate * (shiftMs / 1000));
        const zoomWidth = Math.floor(currentSampleRate * 0.5); // 500ms幅
        const zoomOffset = Math.floor(currentSampleRate * 0.01); // 10ms手前から表示

        for (let fIdx = 0; fIdx < recordedFiles.length; fIdx++) {
            const file = recordedFiles[fIdx]; updateLog(`処理中: ${file.name}`);
            const { rawIRs, numChannels, recCaches } = await analyzeSingleFile(file, L, playbacks, statusText);
            if (refPeak === null && fIdx === 0) {
                let m = 0; rawIRs[0].forEach((v, i) => { if(Math.abs(v)>m){ m=Math.abs(v); refPeak=i; } });
            }
            let shift = (targetIdx - refPeak) % L; if (shift < 0) shift += L;
            const finalIRs = [], filePreview = { name: file.name, channels: [] };

            for (let ch = 0; ch < numChannels; ch++) {
                const out = new Float32Array(L);
                let chMax = 0, chPeakIdx = 0;
                for (let i = 0; i < L; i++) {
                    const v = rawIRs[ch][i] * gain;
                    const pos = (i + shift) % L; out[pos] = v;
                    if (Math.abs(v) > chMax) { chMax = Math.abs(v); chPeakIdx = pos; }
                }
                finalIRs.push(out);

                // ★ズーム領域の切り出し (巡回シフト対応)
                const slice = new Float32Array(zoomWidth);
                for (let i = 0; i < zoomWidth; i++) {
                    slice[i] = out[(targetIdx - zoomOffset + i + L) % L];
                }
                filePreview.channels.push({ recCache: recCaches[ch], irSlice: slice });

                const pTime = (chPeakIdx / currentSampleRate) * 1000;
                batchSummary.push({ fileName: file.name, ch: ch+1, maxLinear: chMax.toFixed(4), maxDb: toDb(chMax), peakTime: pTime.toFixed(2) });
                const row = document.createElement('tr'); if (chMax > 1.0) row.className = 'clip-warn';
                row.innerHTML = `<td>${file.name}</td><td>${ch+1}</td><td>${chMax.toFixed(4)}</td><td>${toDb(chMax)}</td><td>${pTime.toFixed(2)}</td>`;
                resultTableBody.appendChild(row);
            }
            previewCache.push(filePreview);
            const wav = new wavefile.WaveFile(); wav.fromScratch(numChannels, currentSampleRate, '32f', finalIRs);
            if (originalBitDepth !== '32f') wav.toBitDepth(originalBitDepth);
            const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([wav.toBuffer()], { type: 'audio/wav' })); a.download = `IR_${file.name}`; a.click();
            await new Promise(r => setTimeout(r, 600)); 
            updateDropdowns(fIdx);
        }
        statusText.textContent = "完了"; csvBtn.style.display = "block";
    } catch(e) { updateLog("エラー: " + e.message); } finally { scanBtn.disabled = processBtn.disabled = false; }
});

csvBtn.addEventListener('click', () => {
    let csv = "\uFEFFFile Name,Channel,Max (Linear),Max (dBFS),Peak Time (ms)\n";
    batchSummary.forEach(e => { csv += `${e.fileName},${e.ch},${e.maxLinear},${e.maxDb},${e.peakTime}\n`; });
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); a.download = `Report.csv`; a.click();
});

function updateDropdowns(fIdx = 0) {
    viewFileSelect.innerHTML = ''; previewCache.forEach((f, i) => { const o = document.createElement('option'); o.value = i; o.textContent = f.name; viewFileSelect.appendChild(o); });
    viewFileSelect.disabled = false; viewFileSelect.value = fIdx;
    updateChannelDropdown(fIdx, 0);
}

function updateChannelDropdown(fIdx, cIdx = 0) {
    viewChannelSelect.innerHTML = ''; previewCache[fIdx].channels.forEach((_, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `Ch ${i+1}`; viewChannelSelect.appendChild(o); });
    viewChannelSelect.disabled = false; viewChannelSelect.value = cIdx;
    renderPreview(fIdx, cIdx);
}

viewFileSelect.addEventListener('change', e => updateChannelDropdown(parseInt(e.target.value), 0));
viewChannelSelect.addEventListener('change', e => renderPreview(parseInt(viewFileSelect.value), parseInt(e.target.value)));

function renderPreview(fIdx, cIdx) {
    const data = previewCache[fIdx].channels[cIdx];
    drawCachedWaveform(referenceCache, 'canvasOrig', '#00ffff');
    drawCachedWaveform(data.recCache, 'canvasRec', '#ff00ff');
    // 下記の10msは zoomOffset に対応
    drawRawZoom(data.irSlice, 'canvasIRRaw', '#ffffff', 10);
    drawETC(data.irSlice, 'waveformCanvas', '#00ff00', 10);
}

// --- 描画関数1: 圧縮波形（ピークすり抜け防止・バグ修正版） ---
function drawCachedWaveform(cache, canvasId, color) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    c.width = c.offsetWidth; 
    c.height = c.offsetHeight; 
    ctx.clearRect(0, 0, c.width, c.height);
    
    ctx.strokeStyle = color; 
    ctx.beginPath();
    
    const points = cache.length / 2;
    const step = Math.max(1, points / c.width);
    
    for(let i = 0; i < c.width; i++){
        let min = 0, max = 0;
        const startIdx = Math.floor(i * step);
        const endIdx = Math.floor((i + 1) * step);
        
        // そのピクセル区間内に含まれるキャッシュの最大・最小を再集計
        for (let j = startIdx; j < endIdx && j < points; j++) {
            if (cache[j * 2] < min) min = cache[j * 2];
            if (cache[j * 2 + 1] > max) max = cache[j * 2 + 1];
        }

        const yMin = (0.5 - min * 0.5) * c.height;
        const yMax = (0.5 - max * 0.5) * c.height;
        
        // 波形を隙間なく塗りつぶすように上下に線を引いてつなぐ
        if (i === 0) { 
            ctx.moveTo(i, yMin); 
            ctx.lineTo(i, yMax); 
        } else { 
            ctx.lineTo(i, yMax); 
            ctx.lineTo(i, yMin); 
        }
    }
    ctx.stroke();
}

// ★Rawズーム波形描画 (ピークすり抜け防止版)
function drawRawZoom(slice, canvasId, color, offsetMs) {
    const c = document.getElementById(canvasId), ctx = c.getContext('2d');
    c.width = c.offsetWidth; c.height = c.offsetHeight; ctx.clearRect(0, 0, c.width, c.height);
    
    // 0ms(基準点)の赤いガイド線
    const x0 = (offsetMs / 500) * c.width;
    ctx.strokeStyle = "rgba(255,0,0,0.5)"; ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, c.height); ctx.stroke();
    
    ctx.strokeStyle = color; ctx.beginPath();
    const step = Math.max(1, slice.length / c.width);
    
    for(let i = 0; i < c.width; i++) {
        let min = 0, max = 0;
        const startIdx = Math.floor(i * step);
        const endIdx = Math.floor((i + 1) * step);
        
        // そのピクセル区間内をすべて調べてピークを絶対に逃さない
        for (let j = startIdx; j < endIdx && j < slice.length; j++) {
            if (slice[j] > max) max = slice[j];
            if (slice[j] < min) min = slice[j];
        }
        
        const yMin = (0.5 - min * 0.5) * c.height;
        const yMax = (0.5 - max * 0.5) * c.height;
        
        if (i === 0) { ctx.moveTo(i, yMin); ctx.lineTo(i, yMax); }
        else { ctx.lineTo(i, yMax); ctx.lineTo(i, yMin); }
    }
    ctx.stroke();
}

// ★ETC描画 (ピークすり抜け防止版)
function drawETC(slice, canvasId, color, offsetMs) {
    const c = document.getElementById(canvasId), ctx = c.getContext('2d');
    c.width = c.offsetWidth; c.height = c.offsetHeight; ctx.clearRect(0, 0, c.width, c.height);
    
    const x0 = (offsetMs / 500) * c.width;
    ctx.strokeStyle = "rgba(255,0,0,0.5)"; ctx.beginPath(); ctx.moveTo(x0, 0); ctx.lineTo(x0, c.height); ctx.stroke();

    ctx.fillStyle = "#444"; ctx.font = "10px sans-serif";
    [0, -20, -40, -60, -80].forEach(db => {
        const y = (db / -80) * c.height;
        ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(c.width, y); ctx.strokeStyle = "#222"; ctx.stroke();
        ctx.fillText(db + "dB", 5, y + 10);
    });

    ctx.strokeStyle = color; ctx.beginPath();
    const step = Math.max(1, slice.length / c.width);
    
    for(let i = 0; i < c.width; i++) {
        let maxAbs = 0;
        const startIdx = Math.floor(i * step);
        const endIdx = Math.floor((i + 1) * step);
        
        // そのピクセル区間内の最大絶対値を拾う
        for (let j = startIdx; j < endIdx && j < slice.length; j++) {
            const val = Math.abs(slice[j]);
            if (val > maxAbs) maxAbs = val;
        }
        
        // 振幅値(0.9など)からdB値に変換する
        let db = maxAbs > 0 ? 20 * Math.log10(maxAbs) : -144;
        if (db > 0) db = 0; if (db < -80) db = -80;
        
        const y = (db / -80) * c.height;
        if (i === 0) ctx.moveTo(i, y); else ctx.lineTo(i, y);
    }
    ctx.stroke();
}