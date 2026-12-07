/**
 * NIKO Bridge Web Bluetooth Client + Interactive Vehicle Simulator
 * ----------------------------------------------------------------
 * Connects directly from Chrome (Android or Laptop) to ESP32 CAN-BRIDGE-V2
 * over Web Bluetooth, streams live raw CAN frames (7a100011), reads decoded
 * telemetry (7a100002), and pushes discovered Translation Matrix rules (7a10000f).
 */

import { formatCanId } from "./can_ai_engine.js";

export const NIKO_SERVICE_UUID = "7a100001-0000-4000-8000-00805f9b34fb";
export const NIKO_DATA_UUID = "7a100002-0000-4000-8000-00805f9b34fb";
export const NIKO_CONFIG_UUID = "7a100003-0000-4000-8000-00805f9b34fb";
export const NIKO_MATRIX_UUID = "7a10000f-0000-4000-8000-00805f9b34fb";
export const NIKO_RAW_CAN_UUID = "7a100011-0000-4000-8000-00805f9b34fb";

export class NikoBridgeWebClient {
  constructor() {
    this.device = null;
    this.server = null;
    this.service = null;
    this.chars = {};
    this.demoMode = false;
    this.demoState = {
      batteryConnected: false,
      trueSoc: 82.0,
      trueVoltage: 53.4,
      counter: 0,
    };
  }

  get isConnected() {
    return this.demoMode || Boolean(this.device && this.device.gatt && this.device.gatt.connected);
  }

  get hasRawCanStream() {
    return this.demoMode || Boolean(this.chars.rawCan);
  }

  async connectBle() {
    if (!navigator.bluetooth) {
      throw new Error("Web Bluetooth is not supported in this browser. Open this page in Chrome on Android or Desktop.");
    }
    this.demoMode = false;
    this.device = await navigator.bluetooth.requestDevice({
      filters: [
        { namePrefix: "CAN-BRIDGE" },
        { services: [NIKO_SERVICE_UUID] },
      ],
      optionalServices: [NIKO_SERVICE_UUID],
    });
    this.server = await this.device.gatt.connect();
    this.service = await this.server.getPrimaryService(NIKO_SERVICE_UUID);

    this.chars.data = await this.service.getCharacteristic(NIKO_DATA_UUID);
    this.chars.config = await this.service.getCharacteristic(NIKO_CONFIG_UUID);
    try {
      this.chars.matrix = await this.service.getCharacteristic(NIKO_MATRIX_UUID);
    } catch {
      this.chars.matrix = null;
    }
    try {
      this.chars.rawCan = await this.service.getCharacteristic(NIKO_RAW_CAN_UUID);
    } catch {
      this.chars.rawCan = null;
    }

    // Register as dashboard + voltage-capable client
    await this.chars.config.writeValue(new Uint8Array([0x44]));
    await this.chars.config.writeValue(new Uint8Array([0x56]));
    return {
      name: this.device.name || "CAN-BRIDGE-V2",
      rawCanSupported: Boolean(this.chars.rawCan),
      matrixSupported: Boolean(this.chars.matrix),
    };
  }

  enableDemoMode() {
    this.disconnect();
    this.demoMode = true;
    this.demoState = {
      batteryConnected: false,
      trueSoc: 82.0,
      trueVoltage: 53.4,
      counter: 0,
    };
  }

  disconnect() {
    if (this.device && this.device.gatt && this.device.gatt.connected) {
      this.device.gatt.disconnect();
    }
    this.device = null;
    this.server = null;
    this.service = null;
    this.chars = {};
    this.demoMode = false;
  }

  /** Set CAN bus baud rate on ESP32 raw sniffer (125, 250, 500 kbps). */
  async setBaudRate(kbps) {
    if (this.demoMode) return;
    if (!this.chars.rawCan) return;
    const code = kbps === 125 ? 1 : kbps === 500 ? 5 : 2;
    await this.chars.rawCan.writeValue(new Uint8Array([0x02, code]));
  }

  /**
   * Capture raw CAN frames over `durationMs` into a map:
   * { "0x18FF28F4": { id, extd, dlc, samples: [[b0..b7], ...] } }
   */
  async captureWindow(durationMs = 3500, { demoBatteryConnected = true, demoSoc = 82, demoVolt = 53.4 } = {}, onProgress = null) {
    const framesById = {};
    const t0 = performance.now();

    if (this.demoMode) {
      const steps = 10;
      for (let i = 0; i < steps; i++) {
        await new Promise((r) => setTimeout(r, Math.max(80, durationMs / steps)));
        this.demoState.counter = (this.demoState.counter + 1) & 0xFF;
        const c = this.demoState.counter;

        // 5 simulated Vehicle-Only CAN IDs (controller, dash, pedal, steering, lights)
        const vehicleFrames = [
          { id: 0x0CF11E05, extd: true, data: [0x00, 0x00, c, 0x10, 0x00, 0x20, (c * 37) & 0xFF, 0x01] },
          { id: 0x0CF11F05, extd: true, data: [0x32, 0x00, 0x00, 0x00, c & 0x0F, 0x00, 0x00, (c * 13) & 0xFF] },
          { id: 0x18F0010B, extd: true, data: [0x01, 0x00, 0x4E, 0x00, 0x00, 0x00, 0xFF, 0xFF] },
          { id: 0x201, extd: false, data: [0x00, 0x04, 0x00, c, 0x00, 0x00, 0x00, (c ^ 0xA5) & 0xFF] },
          { id: 0x305, extd: false, data: [0x11, 0x22, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00] },
        ];

        const batch = [...vehicleFrames];

        if (demoBatteryConnected) {
          // 3 simulated Unknown BMS IDs (SOC = 0.5%/bit at Byte 2; Pack Voltage = 0.1V/bit uint16 LE at Bytes 4-5; rolling counter at Byte 6; CRC at Byte 7)
          const socRaw = Math.round(demoSoc / 0.5); // e.g., 82% -> 164 (0xA4)
          const voltRaw = Math.round(demoVolt * 10) + ((i % 2) ? 0 : 1); // tiny 0.1V realistic flicker
          const vLo = voltRaw & 0xFF;
          const vHi = (voltRaw >> 8) & 0xFF;
          const crc = (socRaw ^ vLo ^ vHi ^ c ^ 0x5A) & 0xFF;

          batch.push(
            { id: 0x18FF50E5, extd: true, data: [0x01, 0x1A, socRaw, 0x00, vLo, vHi, c, crc] },
            { id: 0x18FF51E5, extd: true, data: [0x0C, 0xEC, 0x0C, 0xE6, 0x1D, 0x1B, c, (c * 71) & 0xFF] },
            { id: 0x18FF52E5, extd: true, data: [0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00] },
          );
        }

        for (const f of batch) {
          const key = formatCanId(f.id, f.extd);
          if (!framesById[key]) framesById[key] = { id: f.id, extd: f.extd, dlc: f.data.length, samples: [] };
          framesById[key].samples.push([...f.data]);
        }
        if (onProgress) onProgress(Math.min(1, (i + 1) / steps), Object.keys(framesById).length);
      }
      return framesById;
    }

    if (!this.chars.rawCan) {
      throw new Error("This ESP32 Bridge firmware doesn't have the Raw CAN Stream (7a100011) characteristic yet. Flash the updated Bridge firmware or paste a serial bus map.");
    }

    // Command 0x01: reset raw CAN ring buffer on ESP32
    await this.chars.rawCan.writeValue(new Uint8Array([0x01]));

    while (performance.now() - t0 < durationMs) {
      const dv = await this.chars.rawCan.readValue();
      const bytes = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
      // Packet format: [version=1, count, (flags, id_le32, dlc, data[8]) * count]
      if (bytes.length >= 2 && bytes[0] === 1) {
        const count = bytes[1];
        let off = 2;
        for (let i = 0; i < count && off + 14 <= bytes.length; i++) {
          const flags = bytes[off];
          const extd = (flags & 0x01) !== 0;
          const id =
            (bytes[off + 1]) |
            (bytes[off + 2] << 8) |
            (bytes[off + 3] << 16) |
            (bytes[off + 4] << 24);
          const dlc = Math.min(8, bytes[off + 5]);
          const data = Array.from(bytes.slice(off + 6, off + 6 + dlc));
          off += 14;

          const key = formatCanId(id >>> 0, extd);
          if (!framesById[key]) framesById[key] = { id: id >>> 0, extd, dlc, samples: [] };
          framesById[key].samples.push(data);
        }
      }
      if (onProgress) {
        onProgress(Math.min(1, (performance.now() - t0) / durationMs), Object.keys(framesById).length);
      }
      await new Promise((r) => setTimeout(r, 90));
    }

    return framesById;
  }

  /**
   * Push discovered SOC & Voltage rules to the ESP32 Translation Matrix (7a10000f).
   * Wire format matches Niko-CAN-Bridge/src/translation_matrix.h (RuleWireSize = 23 bytes).
   */
  async pushMatrixRules(socRule, voltRule) {
    if (this.demoMode) {
      await new Promise((r) => setTimeout(r, 400));
      return { ok: true, demo: true, ruleCount: (socRule ? 1 : 0) + (voltRule ? 1 : 0) };
    }
    if (!this.chars.matrix) {
      throw new Error("Bridge Translation Matrix characteristic (7a10000f) not available.");
    }

    const encodeRule = (rule, targetType) => {
      // Matches TranslationMatrix::decodeRule (23 bytes):
      // [0] type (1=SOC, 2=Voltage), [1] flags (bit0=extd, bit1=bigEndian),
      // [2..5] canId LE32, [6] byteOffset, [7] byteLen,
      // [8..11] scale float32 LE, [12..15] offset float32 LE, [16..22] reserved(0)
      const buf = new ArrayBuffer(25);
      const dv = new DataView(buf);
      const u8 = new Uint8Array(buf);
      u8[0] = 0x02; // CMD_ADD_RULE
      u8[1] = targetType === 1 ? 0 : 1; // rule index
      u8[2] = targetType;
      u8[3] = (rule.extd ? 1 : 0) | (rule.endian === "be" ? 2 : 0);
      dv.setUint32(4, rule.id >>> 0, true);
      u8[8] = rule.byteOffset;
      u8[9] = rule.byteLen;
      dv.setFloat32(10, rule.scale, true);
      dv.setFloat32(14, rule.offset || 0, true);
      return u8;
    };

    // 0x01: Stage new matrix (canTxEnabled = 0, listen-safe)
    await this.chars.matrix.writeValue(new Uint8Array([0x01, 0x00]));
    let count = 0;
    if (socRule) {
      await this.chars.matrix.writeValue(encodeRule(socRule, 1));
      count++;
    }
    if (voltRule) {
      await this.chars.matrix.writeValue(encodeRule(voltRule, 2));
      count++;
    }
    // 0x03: Commit & save to NVS
    await this.chars.matrix.writeValue(new Uint8Array([0x03]));
    return { ok: true, demo: false, ruleCount: count };
  }
}
