'use strict';

let fileOrig = null;
let recordedFiles = [];
let generatedIRData = null;
let averagedRecordedData = [];
let referenceData = null;
let currentSampleRate = 96000;
let originalBitDepth = "32f";
let batchSummary = []; 
let batchReferencePeakIndex = null; // ★追加: 全ファイル共通のシフト計算用基準ピーク

const logElement = document.getElementById('log');
const scanBtn = document.getElementById('scanBtn');
const processBtn = document.getElementById('processBtn');
const csvBtn = document.getElementById('csvBtn');
const resultTableBody = document.getElementById('resultTableBody');
const viewChannelSelect = document.getElementById('viewChannelSelect');

function updateLog(msg) {
    logElement.textContent += `\n[${new Date().toLocaleTimeString()}] ${msg}\n`;
    logElement.scrollTop = logElement.scrollHeight;
}

const forceUIUpdate = async () => {
    return new Promise(resolve => {
        requestAnimationFrame(() => setTimeout(resolve, 10));
    });
};

function toDb(linear) {
    if (linear <= 0) return -144;
    const db = 20 * Math.log10(linear);
    return db.toFixed(2);
}

function setupDropZone(id, inputId, displayNameId, type) {
    const zone = document.getElementById(id);
    const input = document.getElementById(inputId);
    const display = document.getElementById(displayNameId);

    zone.addEventListener('click', (e) => {
        if (e.target !== input) input.click();
    });
    
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', (e) => {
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
                updateLog(`再生音源を受理: ${fileOrig.name}`);
            } else {
                recordedFiles = Array.from(files).filter(f => f.name.toLowerCase().endsWith('.wav'));
                display.textContent = `${recordedFiles.length} ファイル選択済`;
                updateLog(`録音音源を ${recordedFiles.length} ファイル受理しました。`);
                batchReferencePeakIndex = null; // ★ファイルが変更されたら基準ピークをリセット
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
    try {
        f = (typeof FFT === 'function') ? new FFT(N) : (typeof FFT.complex === 'function') ? new FFT.complex(N) : null;
    } catch(e) { console.error(e); }
    
    if (!f) throw new Error("FFTライブラリがロードされていません。");

    const fftMethod = f.fft || f.transform || f.forward || f.realTransform;
    const ifftMethod = f.ifft || f.inverseTransform || f.inverse || f.fromComplex;

    const Xf = new Float64Array(N * 2);
    const Yf = new Float64Array(N * 2);
    const xComp = new Float64Array(N * 2);
    const yComp = new Float64Array(N * 2);

    for (let i = 0; i < N; i++) {
        xComp[i * 2] = origData[i];
        yComp[i * 2] = recData[i];
    }

    fftMethod.call(f, Xf, xComp);
    fftMethod.call(f, Yf, yComp);

    const Hf = new Float64Array(N * 2);
    const epsilon = 1e-12;
    for (let i = 0; i < Xf.length; i += 2) {
        const d = Xf[i]**2 + Xf[i+1]**2 + epsilon;
        Hf[i] = (Yf[i] * Xf[i] + Yf[i+1] * Xf[i+1]) / d;
        Hf[i+1] = (Yf[i+1] * Xf[i] - Yf[i] * Xf[i+1]) / d;
    }

    const irC = new Float64Array(N * 2);
    ifftMethod.call(f, irC, Hf);

    const res = new Float32Array(N);
    for (let i = 0; i < N; i++) res[i] = irC[i * 2];
    return res;
}

async function analyzeSingleFile(fileRec, L, playbacks, statusText) {
    const wavO = new wavefile.WaveFile(new Uint8Array(await fileOrig.arrayBuffer()));
    const wavR = new wavefile.WaveFile(new Uint8Array(await fileRec.arrayBuffer()));

    if (wavO.fmt.sampleRate !== wavR.fmt.sampleRate) throw new Error("サンプリングレート不一致");
    
    currentSampleRate = wavO.fmt.sampleRate;
    originalBitDepth = wavO.bitDepth;

    let bitScale = 1.0;
    if (originalBitDepth === '16') bitScale = 32768;
    else if (originalBitDepth === '24') bitScale = 8388608;
    else if (originalBitDepth === '32') bitScale = 2147483648;

    const rawSamplesO = (wavO.fmt.numChannels > 1) ? wavO.getSamples(false)[0] : wavO.getSamples(false);
    const finalO = new Float32Array(L);
    for (let i = 0; i < L; i++) finalO[i] = (rawSamplesO[i] || 0) / bitScale;
    
    referenceData = finalO;
    const numChannels = wavR.fmt.numChannels;
    const allRawSamplesR = (numChannels > 1) ? wavR.getSamples(false) : [wavR.getSamples(false)];
    
    const rawIRs = [];
    const localAveragedData = [];

    for (let ch = 0; ch < numChannels; ch++) {
        statusText.textContent = `解析中... (Ch ${ch + 1}/${numChannels})`;
        await forceUIUpdate();

        const dR = allRawSamplesR[ch];
        const finalR = new Float32Array(L);
        const availableCycles = Math.floor(dR.length / L);
        const actualPlaybacks = Math.min(playbacks, availableCycles);

        if (actualPlaybacks > 1) {
            for (let i = 0; i < L; i++) {
                let sum = 0;
                for (let j = 1; j < actualPlaybacks; j++) sum += dR[j * L + i] || 0;
                finalR[i] = sum / ((actualPlaybacks - 1) * bitScale);
            }
        } else {
            for (let i = 0; i < L; i++) finalR[i] = (dR[i] || 0) / bitScale;
        }
        
        localAveragedData.push(finalR);
        rawIRs.push(computeIR(finalO, finalR));
    }

    return { rawIRs, numChannels, localAveragedData };
}

// ==========================================
// 1. スキャン処理（真の最大値と、シフト基準ピークを探す）
// ==========================================
scanBtn.addEventListener('click', async () => {
    if (!fileOrig || recordedFiles.length === 0) return alert("ファイルを選択してください");
    
    const L = Math.pow(2, parseInt(document.getElementById('orderInput').value));
    const playbacks = parseInt(document.getElementById('playbackCount').value);
    const statusText = document.getElementById('infoStatus');

    scanBtn.disabled = true;
    processBtn.disabled = true;
    statusText.textContent = "スキャン中...";
    updateLog("=== 全ファイルのスキャンを開始します ===");

    let maxFoundAcrossAll = 0;
    let peakIdxAcrossAll = 0;

    try {
        for (let fIdx = 0; fIdx < recordedFiles.length; fIdx++) {
            const file = recordedFiles[fIdx];
            const { rawIRs } = await analyzeSingleFile(file, L, playbacks, statusText);
            
            rawIRs.forEach(ir => {
                ir.forEach((v, idx) => {
                    const absV = Math.abs(v);
                    // 全ファイルの全チャンネルを通して、絶対的な最大振幅とその位置を記憶
                    if (absV > maxFoundAcrossAll) {
                        maxFoundAcrossAll = absV;
                        peakIdxAcrossAll = idx;
                    }
                });
            });
            updateLog(`スキャン中: ${file.name} (完了)`);
        }

        if (maxFoundAcrossAll > 0) {
            batchReferencePeakIndex = peakIdxAcrossAll; // ★全ファイルのシフト基準として保存
            const suggested = 0.9 / maxFoundAcrossAll;
            document.getElementById('gainInput').value = suggested.toFixed(6);
            document.querySelector('input[name="gainMode"][value="manual"]').checked = true;
            updateLog(`スキャン完了。最大振幅: ${maxFoundAcrossAll.toFixed(4)} -> 推奨ゲイン: x${suggested.toFixed(4)}`);
            updateLog(`位相の基準位置を全ファイルの最大ピークに設定しました。`);
        }
        statusText.textContent = "スキャン完了";
    } catch(e) {
        updateLog("スキャンエラー: " + e.message);
    } finally {
        scanBtn.disabled = false;
        processBtn.disabled = false;
    }
});

// ==========================================
// 2. バッチ解析＆保存
// ==========================================
processBtn.addEventListener('click', async () => {
    if (!fileOrig || recordedFiles.length === 0) return alert("ファイルを選択してください");

    const L = Math.pow(2, parseInt(document.getElementById('orderInput').value));
    const playbacks = parseInt(document.getElementById('playbackCount').value);
    const shiftMs = parseFloat(document.getElementById('shiftInput').value) || 0;
    const statusText = document.getElementById('infoStatus');
    const appliedGain = parseFloat(document.getElementById('gainInput').value) || 0.9;

    scanBtn.disabled = true;
    processBtn.disabled = true;
    csvBtn.style.display = "none";
    resultTableBody.innerHTML = '';
    batchSummary = [];

    updateLog("=== バッチ解析・書き出しを開始します ===");

    try {
        let referencePeak = batchReferencePeakIndex;

        for (let fIdx = 0; fIdx < recordedFiles.length; fIdx++) {
            const file = recordedFiles[fIdx];
            updateLog(`処理中: ${file.name}`);
            
            const { rawIRs, numChannels, localAveragedData } = await analyzeSingleFile(file, L, playbacks, statusText);
            averagedRecordedData = localAveragedData;

            // 各ファイルの最大ピークを探す（サマリー表示用）
            let fileMaxAbs = 0;
            let filePeakIdx = 0;
            rawIRs.forEach(ir => {
                ir.forEach((v, idx) => {
                    if (Math.abs(v) > fileMaxAbs) { fileMaxAbs = Math.abs(v); filePeakIdx = idx; }
                });
            });

            // ★Scanをスキップした場合、最初のファイルのピークを全体の位相基準にする
            if (referencePeak === null && fIdx === 0) {
                referencePeak = filePeakIdx;
                updateLog(`※スキャン未実行のため、1つ目のファイル(${file.name})を全ファイルの位相基準に設定します。`);
            }

            // ★基準ピーク(referencePeak)に基づく共通のシフト量を計算
            const targetIdx = Math.floor(currentSampleRate * (shiftMs / 1000));
            let commonShift = (targetIdx - referencePeak) % L;
            if (commonShift < 0) commonShift += L;

            const finalIRs = [];
            for (let ch = 0; ch < numChannels; ch++) {
                const out = new Float32Array(L);
                let chMax = 0;
                let chPeakIdx = 0;

                for (let i = 0; i < L; i++) {
                    const v = rawIRs[ch][i] * appliedGain;
                    // ★全ファイル共通のシフト量を適用（位相差を保持）
                    const targetPos = (i + commonShift) % L;
                    out[targetPos] = v;
                    
                    if (Math.abs(v) > chMax) { chMax = Math.abs(v); chPeakIdx = targetPos; }
                }
                finalIRs.push(out);

                // サマリーデータ追加（出力波形のピーク位置＝ディレイタイム）
                const peakTimeMs = (chPeakIdx / currentSampleRate) * 1000;
                const entry = {
                    fileName: file.name,
                    ch: ch + 1,
                    maxLinear: chMax.toFixed(4),
                    maxDb: toDb(chMax),
                    peakTime: peakTimeMs.toFixed(2)
                };
                batchSummary.push(entry);
                
                const row = document.createElement('tr');
                if (chMax > 1.0) row.className = 'clip-warn';
                row.innerHTML = `<td>${entry.fileName}</td><td>${entry.ch}</td><td>${entry.maxLinear}</td><td>${entry.maxDb}</td><td>${entry.peakTime}</td>`;
                resultTableBody.appendChild(row);
            }

            generatedIRData = finalIRs;

            // 保存処理
            const wav = new wavefile.WaveFile();
            wav.fromScratch(numChannels, currentSampleRate, '32f', finalIRs);
            if (originalBitDepth !== '32f') wav.toBitDepth(originalBitDepth);
            
            const a = document.createElement('a');
            a.href = URL.createObjectURL(new Blob([wav.toBuffer()], { type: 'audio/wav' }));
            a.download = `IR_${file.name}`;
            a.click();

            if (viewChannelSelect) {
                viewChannelSelect.innerHTML = '';
                for (let i = 0; i < numChannels; i++) {
                    const opt = document.createElement('option');
                    opt.value = i; opt.textContent = `Ch ${i + 1}`;
                    viewChannelSelect.appendChild(opt);
                }
                viewChannelSelect.disabled = false;
                viewChannelSelect.value = "0";
            }
            drawWaveform(referenceData, 'canvasOrig', '#00ffff');
            drawWaveform(averagedRecordedData[0], 'canvasRec', '#ff00ff');
            drawWaveform(generatedIRData[0], 'waveformCanvas', '#00ff00');

            await new Promise(r => setTimeout(r, 600)); 
        }

        updateLog("=== 全処理完了 ===");
        statusText.textContent = "完了";
        csvBtn.style.display = "block";

    } catch(e) {
        updateLog("解析エラー: " + e.message);
    } finally {
        scanBtn.disabled = false;
        processBtn.disabled = false;
    }
});

csvBtn.addEventListener('click', () => {
    let csvContent = "\uFEFFFile Name,Channel,Max (Linear),Max (dBFS),Peak Time (ms)\n";
    batchSummary.forEach(e => {
        csvContent += `${e.fileName},${e.ch},${e.maxLinear},${e.maxDb},${e.peakTime}\n`;
    });
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `IR_Batch_Report_${new Date().getTime()}.csv`;
    a.click();
});

viewChannelSelect.addEventListener('change', (e) => {
    const ch = parseInt(e.target.value);
    if (averagedRecordedData[ch] && generatedIRData[ch]) {
        drawWaveform(averagedRecordedData[ch], 'canvasRec', '#ff00ff');
        drawWaveform(generatedIRData[ch], 'waveformCanvas', '#00ff00');
    }
});

function drawWaveform(data, canvasId, color) {
    const c = document.getElementById(canvasId);
    if (!c) return;
    const ctx = c.getContext('2d');
    c.width = c.offsetWidth;
    c.height = c.offsetHeight;
    ctx.clearRect(0, 0, c.width, c.height);
    ctx.strokeStyle = color;
    ctx.beginPath();
    const step = Math.max(1, Math.floor(data.length / c.width));
    for(let i = 0; i < c.width; i++){
        let min = 0, max = 0;
        for (let j = 0; j < step; j++) {
            const idx = i * step + j;
            if (idx < data.length) {
                if (data[idx] > max) max = data[idx];
                if (data[idx] < min) min = data[idx];
            }
        }
        const yMin = (0.5 - min * 0.5) * c.height;
        const yMax = (0.5 - max * 0.5) * c.height;
        if (i === 0) { ctx.moveTo(i, yMin); ctx.lineTo(i, yMax); }
        else { ctx.lineTo(i, yMax); ctx.lineTo(i, yMin); }
    }
    ctx.stroke();
}