import assert from "node:assert/strict";
import test from "node:test";

class TestPort {
  constructor() {
    this.messages = [];
    this.onmessage = null;
  }

  postMessage(message) {
    this.messages.push(message);
  }
}

globalThis.sampleRate = 48000;
globalThis.AudioWorkletProcessor = class {
  constructor() {
    this.port = new TestPort();
  }
};
globalThis.registerProcessor = () => {};

const {
  FloatRingBuffer,
  VoicePatchCaptureProcessor,
  VoicePatchPlaybackProcessor,
} = await import("../../examples/browser/audio-worklets.mjs");

test("capture converts microphone samples to bounded PCM chunks", () => {
  const processor = new VoicePatchCaptureProcessor({
    processorOptions: { targetSampleRate: 16000, chunkSamples: 4 },
  });
  const input = Float32Array.from({ length: 16 }, (_, index) => index / 16);

  processor.process([[input]], [[new Float32Array(16)]]);

  assert.equal(processor.port.messages.length, 1);
  const pcm = processor.port.messages[0].pcm;
  assert.equal(pcm.byteLength, 8);
  assert.ok(new DataView(pcm).getInt16(6, true) > 0);
});

test("playback bounds queued audio and clears it immediately", () => {
  const processor = new VoicePatchPlaybackProcessor({
    processorOptions: { sourceSampleRate: 24000, capacityMs: 2 },
  });
  const pcm = new ArrayBuffer(256 * 2);
  const view = new DataView(pcm);
  for (let index = 0; index < 256; index += 1) {
    view.setInt16(index * 2, 16384, true);
  }

  processor.port.onmessage({ data: { type: "append", pcm } });
  const audible = new Float32Array(64);
  processor.process([], [[audible]]);
  processor.port.onmessage({ data: { type: "clear" } });
  const cleared = new Float32Array(64);
  processor.process([], [[cleared]]);

  assert.ok(audible.some((sample) => sample > 0));
  assert.ok(cleared.every((sample) => sample === 0));
  const stats = processor.port.messages.at(-1);
  assert.equal(stats.bufferedSampleCount, 0);
  assert.equal(stats.playedSampleCount, 32);
  assert.ok(stats.droppedSampleCount > 0);
});

test("ring overflow keeps the newest samples", () => {
  const ring = new FloatRingBuffer(3);

  ring.push(Float32Array.of(1, 2, 3, 4));

  assert.deepEqual([ring.read(), ring.read(), ring.read()], [2, 3, 4]);
  assert.equal(ring.droppedSamples, 1);
});
