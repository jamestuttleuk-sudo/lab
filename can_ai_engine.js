/**
 * NIKO Zero-Token CAN Reverse-Engineering AI Engine
 * -------------------------------------------------
 * 100% deterministic, zero-token, offline/in-browser Bayesian + linear-regression
 * + Shannon-entropy signal inference engine for isolating Battery BMS SOC% and
 * Pack Voltage from raw CAN frames without a datasheet.
 */

export const SOC_ENCODINGS = [
  { name: "1% / bit (0-100)", bytes: 1, endian: "le", scale: 1.0, offset: 0, prior: 1.00 },
  { name: "0.5% / bit (0-200)", bytes: 1, endian: "le", scale: 0.5, offset: 0, prior: 0.92 },
  { name: "0.4% / bit (J1939 0-250)", bytes: 1, endian: "le", scale: 0.4, offset: 0, prior: 0.90 },
  { name: "0-255 scaled (100/255)", bytes: 1, endian: "le", scale: 100 / 255, offset: 0, prior: 0.78 },
  { name: "0.1% / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.1, offset: 0, prior: 0.93 },
  { name: "0.1% / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.1, offset: 0, prior: 0.91 },
  { name: "0.01% / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.01, offset: 0, prior: 0.85 },
  { name: "0.01% / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.01, offset: 0, prior: 0.83 },
  { name: "0.5% / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.5, offset: 0, prior: 0.72 },
  { name: "0.5% / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.5, offset: 0, prior: 0.70 },
];

export const VOLTAGE_ENCODINGS = [
  { name: "0.1 V / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.1, offset: 0, prior: 1.00 },
  { name: "0.1 V / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.1, offset: 0, prior: 0.98 },
  { name: "0.01 V / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.01, offset: 0, prior: 0.95 },
  { name: "0.01 V / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.01, offset: 0, prior: 0.93 },
  { name: "0.05 V / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.05, offset: 0, prior: 0.82 },
  { name: "0.05 V / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.05, offset: 0, prior: 0.80 },
  { name: "0.001 V / bit (uint16 LE)", bytes: 2, endian: "le", scale: 0.001, offset: 0, prior: 0.78 },
  { name: "0.001 V / bit (uint16 BE)", bytes: 2, endian: "be", scale: 0.001, offset: 0, prior: 0.76 },
  { name: "1 V / bit (uint8)", bytes: 1, endian: "le", scale: 1.0, offset: 0, prior: 0.72 },
  { name: "0.5 V / bit (uint8)", bytes: 1, endian: "le", scale: 0.5, offset: 0, prior: 0.75 },
];

/** Format CAN ID as uppercase hex string (3 digits for STD, 8 digits for EXT). */
export function formatCanId(id, extd = true) {
  const hex = (id >>> 0).toString(16).toUpperCase();
  return "0x" + hex.padStart(extd || id > 0x7FF ? 8 : 3, "0");
}

/** Parse raw serial bus-map text (`[ID] EXT 0x18FF28F4 dlc=8 cnt=12 data=AA BB ...`) into frame map. */
export function parseSerialBusMap(text) {
  const framesById = {};
  const lines = text.split(/\r?\n/);
  const re = /\[ID\]\s+(EXT|STD)\s+0x([0-9A-Fa-f]+)\s+dlc=(\d+)\s+cnt=(\d+)\s+data=([0-9A-Fa-f ]+)/;
  for (const line of lines) {
    const m = line.match(re);
    if (!m) continue;
    const extd = m[1] === "EXT";
    const id = parseInt(m[2], 16);
    const dlc = parseInt(m[3], 10);
    const bytes = m[5].trim().split(/\s+/).map((h) => parseInt(h, 16)).slice(0, dlc);
    const key = formatCanId(id, extd);
    if (!framesById[key]) {
      framesById[key] = { id, extd, dlc, samples: [] };
    }
    framesById[key].samples.push(bytes);
  }
  return framesById;
}

/**
 * Analyze a list of byte-array samples for a single CAN ID inside a capture window.
 * Classifies each byte position as: static, counter, checksum, jitter, or stable-signal.
 */
export function analyzeByteBehavior(samples, dlc) {
  const stats = [];
  for (let pos = 0; pos < dlc; pos++) {
    const vals = samples.map((s) => s[pos]).filter((v) => v !== undefined);
    if (vals.length === 0) {
      stats.push({ pos, role: "empty", uniqueCount: 0, median: 0, entropy: 0, penalty: 1.0 });
      continue;
    }
    const counts = new Map();
    for (const v of vals) counts.set(v, (counts.get(v) || 0) + 1);
    const uniqueCount = counts.size;

    // Shannon entropy (0 = completely static, high = noisy/counter/CRC)
    let entropy = 0;
    for (const c of counts.values()) {
      const p = c / vals.length;
      entropy -= p * Math.log2(p);
    }

    // Detect rolling counters (consecutive +1 mod 256 or +1 mod 16 steps)
    let incSteps = 0;
    let nibbleIncSteps = 0;
    let totalSteps = 0;
    for (let i = 1; i < vals.length; i++) {
      totalSteps++;
      const diff = (vals[i] - vals[i - 1] + 256) & 0xFF;
      if (diff === 1 || diff === 2) incSteps++;
      const lowDiff = ((vals[i] & 0x0F) - (vals[i - 1] & 0x0F) + 16) & 0x0F;
      if (lowDiff === 1) nibbleIncSteps++;
    }
    const isCounter = totalSteps >= 3 && (incSteps / totalSteps >= 0.7 || nibbleIncSteps / totalSteps >= 0.75);

    // Detect high-entropy checksum/CRC bytes (changes almost every frame with big jumps)
    let bigJumps = 0;
    for (let i = 1; i < vals.length; i++) {
      if (Math.abs(vals[i] - vals[i - 1]) > 15) bigJumps++;
    }
    const isChecksum = !isCounter && totalSteps >= 3 && uniqueCount >= Math.min(vals.length * 0.6, 5) && (bigJumps / totalSteps >= 0.6);

    // Compute median / mode value during this stationary snapshot
    const sorted = [...vals].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    const spread = sorted[sorted.length - 1] - sorted[0];

    let role = "signal";
    let penalty = 0.0;
    if (isCounter) {
      role = "counter";
      penalty = 0.85;
    } else if (isChecksum) {
      role = "checksum";
      penalty = 0.82;
    } else if (uniqueCount === 1) {
      role = "stable";
      penalty = 0.0; // Ideal for SOC/Voltage inside a stationary snapshot!
    } else if (spread <= 3) {
      role = "fine-jitter";
      penalty = 0.05; // Normal 0.1V or 1-LSB ADC flicker
    } else {
      role = "volatile";
      penalty = 0.45;
    }

    stats.push({ pos, role, uniqueCount, median, spread, entropy: Number(entropy.toFixed(2)), penalty });
  }
  return stats;
}

/** Known EV BMS CAN ID signature bonus (J1939, CENGO, Zycar, Daly, CANopen, Orion, Curtis). */
export function bmsIdPriorBonus(id, extd) {
  const u = id >>> 0;
  // Classic J1939 BMS / battery pack broadcast ranges (0x18FF____, 0x1AFF____, 0x18F0____, 0x1806E5F4)
  if (extd) {
    if (u === 0x18FF28F4 || u === 0x1AFF28F4) return { bonus: 0.14, hint: "CENGO / Zycar BMS Pack ID" };
    if ((u & 0xFFFF0000) === 0x18FF0000 || (u & 0xFFFF0000) === 0x1AFF0000) {
      return { bonus: 0.09, hint: "J1939 Proprietary B (BMS)" };
    }
    if ((u & 0xFF000000) === 0x18000000 || (u & 0xFF000000) === 0x0C000000) {
      return { bonus: 0.06, hint: "J1939 Extended 29-bit" };
    }
    if ((u & 0xFFFFFF00) === 0x00000100 || (u & 0x00FF0000) === 0x00900000) {
      return { bonus: 0.05, hint: "Daly / Smart BMS Extended" };
    }
  } else {
    // Common 11-bit BMS / CANopen PDO ranges (0x180-0x4FF, 0x351-0x35F Pylontech/SMA/Orion, 0x6B0-0x6B4 Orion)
    if (u >= 0x350 && u <= 0x35F) return { bonus: 0.10, hint: "Standard EV/Lithium BMS (0x35x)" };
    if (u >= 0x6B0 && u <= 0x6B5) return { bonus: 0.10, hint: "Orion BMS ID" };
    if (u >= 0x180 && u <= 0x4FF) return { bonus: 0.04, hint: "CANopen TPDO / Vehicle Standard" };
  }
  return { bonus: 0.0, hint: extd ? "Extended 29-bit" : "Standard 11-bit" };
}

function readRawValue(bytes, pos, len, endian) {
  if (pos + len > bytes.length) return null;
  if (len === 1) return bytes[pos];
  if (endian === "le") return bytes[pos] | (bytes[pos + 1] << 8);
  return (bytes[pos] << 8) | bytes[pos + 1];
}

function medianRawFromSamples(samples, pos, len, endian) {
  const vals = [];
  for (const s of samples) {
    const v = readRawValue(s, pos, len, endian);
    if (v !== null) vals.push(v);
  }
  if (vals.length === 0) return null;
  vals.sort((a, b) => a - b);
  return vals[Math.floor(vals.length / 2)];
}

/**
 * Subtract Vehicle-Only Baseline IDs from Battery-Connected capture.
 * Returns { batteryOnlyIds, sharedChangedIds, ignoredCount }.
 */
export function isolateBatteryIds(vehicleBaselineMap, batteryConnectedMap) {
  const vehicleSet = new Set(Object.keys(vehicleBaselineMap));
  const batteryOnly = {};
  const sharedChanged = {};

  for (const [key, entry] of Object.entries(batteryConnectedMap)) {
    if (!vehicleSet.has(key)) {
      batteryOnly[key] = { ...entry, isolationSource: "battery-only" };
    } else {
      // Fallback: check if a shared ID changed payload significantly when battery connected
      const vEntry = vehicleBaselineMap[key];
      const vLast = vEntry.samples[vEntry.samples.length - 1] || [];
      const bLast = entry.samples[entry.samples.length - 1] || [];
      let diffs = 0;
      for (let i = 0; i < Math.min(vLast.length, bLast.length); i++) {
        if (vLast[i] !== bLast[i]) diffs++;
      }
      if (diffs > 0) {
        sharedChanged[key] = { ...entry, isolationSource: "shared-changed" };
      }
    }
  }

  return {
    batteryOnly,
    sharedChanged,
    ignoredCount: vehicleSet.size,
  };
}

/**
 * Core Zero-Token Bayesian + Multi-Point Regression Scorer.
 * snapshots: Array of { map: framesById, target: number, tolerance: number }
 * mode: "soc" | "voltage"
 */
export function inferSignalCandidates(snapshots, mode = "soc") {
  const encodings = mode === "soc" ? SOC_ENCODINGS : VOLTAGE_ENCODINGS;
  if (!snapshots || snapshots.length === 0) return [];

  const firstMap = snapshots[0].map;
  const candidateIds = Object.keys(firstMap).filter((k) =>
    snapshots.every((snap) => snap.map[k] && snap.map[k].samples.length > 0)
  );

  const results = [];

  for (const key of candidateIds) {
    const refEntry = firstMap[key];
    const dlc = refEntry.dlc || (refEntry.samples[0] ? refEntry.samples[0].length : 0);
    const idPrior = bmsIdPriorBonus(refEntry.id, refEntry.extd);

    // Analyze byte-level behavior across all snapshots (noise/counter/CRC rejection)
    const snapStats = snapshots.map((snap) => analyzeByteBehavior(snap.map[key].samples, dlc));

    for (const enc of encodings) {
      for (let pos = 0; pos <= dlc - enc.bytes; pos++) {
        // Compute noise penalty across the byte(s) used by this candidate
        let maxPenalty = 0;
        let roles = [];
        for (let b = 0; b < enc.bytes; b++) {
          for (const st of snapStats) {
            if (st[pos + b]) {
              if (st[pos + b].penalty > maxPenalty) maxPenalty = st[pos + b].penalty;
              roles.push(st[pos + b].role);
            }
          }
        }
        // Reject obvious rolling counters or CRCs
        if (maxPenalty >= 0.80) continue;

        // Read median raw value at each snapshot
        const rawPoints = [];
        let ok = true;
        for (const snap of snapshots) {
          const raw = medianRawFromSamples(snap.map[key].samples, pos, enc.bytes, enc.endian);
          if (raw === null) {
            ok = false;
            break;
          }
          // Reject 0xFF / 0xFFFF sentinel invalid bytes
          if ((enc.bytes === 1 && raw === 0xFF) || (enc.bytes === 2 && raw === 0xFFFF)) {
            ok = false;
            break;
          }
          rawPoints.push(raw);
        }
        if (!ok) continue;

        // Evaluate decoded values against user's observed readings (within tolerance)
        const decodedPoints = rawPoints.map((r) => r * enc.scale + enc.offset);
        let maxAbsErr = 0;
        let sumSqErr = 0;
        let withinAll = true;
        for (let i = 0; i < snapshots.length; i++) {
          const err = Math.abs(decodedPoints[i] - snapshots[i].target);
          if (err > maxAbsErr) maxAbsErr = err;
          sumSqErr += err * err;
          // Allow generous 1.4x tolerance during candidate discovery, penalize outside 1.0x
          if (err > snapshots[i].tolerance * 1.4) {
            withinAll = false;
            break;
          }
        }
        if (!withinAll) continue;

        // Multi-point delta verification (THE MAGIC STEP when user drives/drains battery!)
        let deltaScore = 1.0;
        let deltaNote = "Single snapshot match (drive/drain for Step 4 confirmation)";
        if (snapshots.length >= 2) {
          const expectedDelta = snapshots[snapshots.length - 1].target - snapshots[0].target;
          const actualDelta = decodedPoints[decodedPoints.length - 1] - decodedPoints[0];

          // If real battery changed, a byte that did NOT change at all is NOT the battery signal!
          if (Math.abs(expectedDelta) >= (mode === "soc" ? 1.0 : 0.2)) {
            if (Math.abs(actualDelta) < 0.001) continue; // Static byte eliminated!
            // Must move in the SAME direction (dropping when drained, rising when charged)
            if (Math.sign(actualDelta) !== Math.sign(expectedDelta)) continue;

            const deltaErr = Math.abs(actualDelta - expectedDelta);
            const deltaTol = Math.max(snapshots[0].tolerance + snapshots[snapshots.length - 1].tolerance, 1.0);
            deltaScore = Math.max(0.15, 1.0 - (deltaErr / (deltaTol * 1.6)));
            deltaNote = `Δ matched: ${decodedPoints[0].toFixed(1)} → ${decodedPoints[decodedPoints.length - 1].toFixed(1)} (expected ${snapshots[0].target} → ${snapshots[snapshots.length - 1].target})`;
          }
        }

        // Fit accuracy score (Gaussian-like likelihood)
        const rmsErr = Math.sqrt(sumSqErr / snapshots.length);
        const avgTol = snapshots.reduce((acc, s) => acc + Math.max(s.tolerance, 0.5), 0) / snapshots.length;
        const fitLikelihood = Math.exp(-0.5 * Math.pow(rmsErr / (avgTol * 0.75), 2));

        // Combine Bayesian posterior score
        const rawScore =
          (0.50 * fitLikelihood + 0.35 * deltaScore + 0.15 * enc.prior) *
          (1.0 - maxPenalty * 0.65) +
          idPrior.bonus;

        // Scale nicely to 1..99% (cap single-snapshot at 74% so UI encourages Step 4 drive verification!)
        const cap = snapshots.length >= 2 ? 99 : 74;
        const confidence = Math.max(1, Math.min(cap, Math.round(rawScore * (snapshots.length >= 2 ? 96 : 72))));

        results.push({
          key,
          id: refEntry.id,
          extd: refEntry.extd,
          dlc,
          byteOffset: pos,
          byteLen: enc.bytes,
          endian: enc.endian,
          scale: enc.scale,
          offset: enc.offset,
          encodingName: enc.name,
          rawPoints,
          decodedPoints: decodedPoints.map((v) => Number(v.toFixed(2))),
          rmsErr: Number(rmsErr.toFixed(2)),
          confidence,
          deltaNote,
          idHint: idPrior.hint,
          isolationSource: refEntry.isolationSource || "battery-only",
        });
      }
    }
  }

  // Sort by confidence desc, then smaller RMS error, then simpler 1-byte/LE encoding
  results.sort((a, b) => {
    if (b.confidence !== a.confidence) return b.confidence - a.confidence;
    if (a.rmsErr !== b.rmsErr) return a.rmsErr - b.rmsErr;
    return a.byteLen - b.byteLen;
  });

  // Deduplicate overlapping guesses on the same (key, byteOffset, byteLen, endian) keeping highest score
  const seen = new Set();
  const deduped = [];
  for (const r of results) {
    const sig = `${r.key}:${r.byteOffset}:${r.byteLen}:${r.endian}`;
    if (seen.has(sig)) continue;
    seen.add(sig);
    deduped.push(r);
  }
  return deduped.slice(0, 12);
}

/** Generate standard industry .DBC file text from discovered SOC & Voltage candidates. */
export function generateDbcText(vehicleName, baudKbps, socRule, voltRule) {
  const safeName = (vehicleName || "UNKNOWN_EV").replace(/[^A-Za-z0-9_]/g, "_");
  const lines = [
    `VERSION "NIKO_LAB_1.0"`,
    ``,
    `NS_ :`,
    `BS_: ${baudKbps * 1000} : 0,0`,
    `BU_: BMS NIKO_BRIDGE`,
    ``,
  ];

  // Group signals by CAN ID
  const byId = new Map();
  const addSig = (rule, sigName, unit, minV, maxV) => {
    if (!rule) return;
    const dbcId = rule.extd ? ((rule.id | 0x80000000) >>> 0) : rule.id;
    if (!byId.has(dbcId)) byId.set(dbcId, { rule, signals: [] });
    const startBit = rule.endian === "le" ? rule.byteOffset * 8 : rule.byteOffset * 8 + 7;
    const byteOrder = rule.endian === "le" ? 1 : 0; // 1 = Intel (LE), 0 = Motorola (BE)
    byId.get(dbcId).signals.push(
      ` SG_ ${sigName} : ${startBit}|${rule.byteLen * 8}@${byteOrder}+ (${rule.scale},${rule.offset}) [${minV}|${maxV}] "${unit}" NIKO_BRIDGE`
    );
  };

  addSig(socRule, "Battery_SOC", "%", 0, 100);
  addSig(voltRule, "Pack_Voltage", "V", 0, 1000);

  for (const [dbcId, group] of byId.entries()) {
    lines.push(`BO_ ${dbcId} ${safeName}_BMS_${group.rule.key.replace("0x", "")}: ${group.rule.dlc || 8} BMS`);
    lines.push(...group.signals);
    lines.push("");
  }
  return lines.join("\n");
}
