/**
 * Thin Web Bluetooth Bridge Client for NIKO CAN Lab (Server-Side AI Edition)
 * Zero AI logic in the browser — all isolation, Bayesian inference, and DBC
 * generation run strictly on the Python server (/api/*).
 */

export const NIKO_SERVICE_UUID = "7a100001-0000-4000-8000-00805f9b34fb";
export const NIKO_DATA_UUID = "7a100002-0000-4000-8000-00805f9b34fb";
export const NIKO_CONFIG_UUID = "7a100003-0000-4000-8000-00805f9b34fb";
export const NIKO_MATRIX_UUID = "7a10000f-0000-4000-8000-00805f9b34fb";
export const NIKO_RAW_CAN_UUID = "7a100011-0000-4000-8000-00805f9b34fb";

export function formatCanId(id, extd = true) {
  const hex = (id >>> 0).toString(16).toUpperCase();
  return "0x" + hex.padStart(extd || id > 0x7FF ? 8 : 3, "0");
}

export class NikoBridgeWebClient {
  constructor() {
    this.device = null;
    this.server = null;
    this.service = null;
    this.chars = {};
    this.demoMode = false;
    this.counter = 0;
  }

  get isConnected() {
    return this.demoMode || Boolean(this.device && this.device.gatt && this.device.gatt.connected);
  }

  async connectBle() {
    if (!navigator.bluetooth) {
      throw new Error("Web Bluetooth requires Chrome on Android or Desktop.");
    }
    this.demoMode = false;
    this.device = await navigator.bluetooth.requestDevice({
      filters: [{ namePrefix: "CAN-BRIDGE" }, { services: [NIKO_SERVICE_UUID] }],
      optionalServices: [NIKO_SERVICE_UUID],
    });
    this.server = await this.device.gatt.connect();
    this.service = await this.server.getPrimaryService(NIKO_SERVICE_UUID);
    this.chars.data = await this.service.getCharacteristic(NIKO_DATA_UUID);
    this.chars.config = await this.service.getCharacteristic(NIKO_CONFIG_UUID);
    try { this.chars.matrix = await this.service.getCharacteristic(NIKO_MATRIX_UUID); } catch { this.chars.matrix = null; }
    try { this.chars.rawCan = await this.service.getCharacteristic(NIKO_RAW_CAN_UUID); } catch { this.chars.rawCan = null; }

    await this.chars.config.writeValue(new Uint8Array([0x44]));
    await this.chars.config.writeValue(new Uint8Array([0x56]));
    return { name: this.device.name || "CAN-BRIDGE-V2", rawCanSupported: Boolean(this.chars.rawCan) };
  }

  enableDemoMode() {
    this.disconnect();
    this.demoMode = true;
    this.counter = 0;
  }

  disconnect() {
    if (this.device && this.device.gatt && this.device.gatt.connected) this.device.gatt.disconnect();
    this.device = null;
    this.chars = {};
    this.demoMode = false;
  }

  async setBaudRate(kbps) {
    if (this.demoMode || !this.chars.rawCan) return;
    const code = kbps === 125 ? 1 : kbps === 500 ? 5 : 2;
    await this.chars.rawCan.writeValue(new Uint8Array([0x02, code]));
  }

  async captureWindow(durationMs = 3500, { demoBatteryConnected = true, demoSoc = 82, demoVolt = 53.4 } = {}, onProgress = null) {
    const framesById = {};
    const t0 = performance.now();

    if (this.demoMode) {
      const steps = 10;
      for (let i = 0; i < steps; i++) {
        await new Promise((r) => setTimeout(r, Math.max(80, durationMs / steps)));
        this.counter = (this.counter + 1) & 0xFF;
        const c = this.counter;
        const batch = [
          { id: 0x0CF11E05, extd: true, data: [0x00, 0x00, c, 0x10, 0x00, 0x20, (c * 37) & 0xFF, 0x01] },
          { id: 0x0CF11F05, extd: true, data: [0x32, 0x00, 0x00, 0x00, c & 0x0F, 0x00, 0x00, (c * 13) & 0xFF] },
          { id: 0x201, extd: false, data: [0x00, 0x04, 0x00, c, 0x00, 0x00, 0x00, (c ^ 0xA5) & 0xFF] },
        ];
        if (demoBatteryConnected) {
          const socRaw = Math.round(demoSoc / 0.5);
          const voltRaw = Math.round(demoVolt * 10) + (i % 2 ? 0 : 1);
          const vLo = voltRaw & 0xFF;
          const vHi = (voltRaw >> 8) & 0xFF;
          batch.push(
            { id: 0x18FF50E5, extd: true, data: [0x01, 0x1A, socRaw, 0x00, vLo, vHi, c, (socRaw ^ vLo ^ vHi ^ c ^ 0x5A) & 0xFF] },
            { id: 0x18FF51E5, extd: true, data: [0x0C, 0xEC, 0x0C, 0xE6, 0x1D, 0x1B, c, (c * 71) & 0xFF] }
          );
        }
        for (const f of batch) {
          const key = formatCanId(f.id, f.extd);
          if (!framesById[key]) framesById[key] = { id: f.id, extd: f.extd, dlc: f.data.length, samples: [] };
          framesById[key].samples.push([...f.data]);
        }
        if (onProgress) onProgress(Math.min(1, (i + 1) / steps));
      }
      return framesById;
    }

    if (!this.chars.rawCan) {
      throw new Error("ESP32 Bridge firmware needs Raw CAN Stream (7a100011) update for live BLE capture.");
    }
    await this.chars.rawCan.writeValue(new Uint8Array([0x01]));
    while (performance.now() - t0 < durationMs) {
      const dv = await this.chars.rawCan.readValue();
      const bytes = new Uint8Array(dv.buffer, dv.byteOffset, dv.byteLength);
      if (bytes.length >= 2 && bytes[0] === 1) {
        const count = bytes[1];
        let off = 2;
        for (let i = 0; i < count && off + 14 <= bytes.length; i++) {
          const extd = (bytes[off] & 0x01) !== 0;
          const id = (bytes[off + 1] | (bytes[off + 2] << 8) | (bytes[off + 3] << 16) | (bytes[off + 4] << 24)) >>> 0;
          const dlc = Math.min(8, bytes[off + 5]);
          const data = Array.from(bytes.slice(off + 6, off + 6 + dlc));
          off += 14;
          const key = formatCanId(id, extd);
          if (!framesById[key]) framesById[key] = { id, extd, dlc, samples: [] };
          framesById[key].samples.push(data);
        }
      }
      if (onProgress) onProgress(Math.min(1, (performance.now() - t0) / durationMs));
      await new Promise((r) => setTimeout(r, 90));
    }
    return framesById;
  }

  async pushMatrixRules(socRule, voltRule) {
    if (this.demoMode) {
      await new Promise((r) => setTimeout(r, 350));
      return { ok: true, demo: true, ruleCount: (socRule ? 1 : 0) + (voltRule ? 1 : 0) };
    }
    if (!this.chars.matrix) throw new Error("Bridge Translation Matrix (7a10000f) unavailable.");
    const encodeRule = (rule, targetType) => {
      const buf = new ArrayBuffer(25);
      const dv = new DataView(buf);
      const u8 = new Uint8Array(buf);
      u8[0] = 0x02;
      u8[1] = targetType === 1 ? 0 : 1;
      u8[2] = targetType;
      u8[3] = (rule.extd ? 1 : 0) | (rule.endian === "be" ? 2 : 0);
      dv.setUint32(4, rule.id >>> 0, true);
      u8[8] = rule.byteOffset;
      u8[9] = rule.byteLen;
      dv.setFloat32(10, rule.scale, true);
      dv.setFloat32(14, rule.offset || 0, true);
      return u8;
    };
    await this.chars.matrix.writeValue(new Uint8Array([0x01, 0x00]));
    let count = 0;
    if (socRule) { await this.chars.matrix.writeValue(encodeRule(socRule, 1)); count++; }
    if (voltRule) { await this.chars.matrix.writeValue(encodeRule(voltRule, 2)); count++; }
    await this.chars.matrix.writeValue(new Uint8Array([0x03]));
    return { ok: true, demo: false, ruleCount: count };
  }
}
