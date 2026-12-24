import assert from "node:assert/strict";
import test from "node:test";

import { VoicePatchMediaClient } from "../../examples/browser/media-client.mjs";

class FakePort {
  constructor() {
    this.messages = [];
    this.onmessage = null;
    this.closed = false;
  }

  postMessage(message) {
    this.messages.push(message);
  }

  close() {
    this.closed = true;
  }
}

class FakeNode {
  constructor(name) {
    this.name = name;
    this.port = new FakePort();
  }

  connect() {}
}

class FakeSocket {
  constructor() {
    this.readyState = 0;
    this.sent = [];
    this.listeners = new Map();
  }

  addEventListener(name, listener) {
    this.listeners.set(name, listener);
  }

  send(message) {
    this.sent.push(message);
  }

  close() {
    this.readyState = 3;
  }

  emit(name, value = {}) {
    this.listeners.get(name)?.(value);
  }
}

function acceptedMessage() {
  return JSON.stringify({
    protocol_version: 1,
    type: "media.accepted",
    session_id: "00000000-0000-0000-0000-000000000001",
    connection_id: "00000000-0000-0000-0000-000000000002",
    input_audio_format: {
      sample_rate_hz: 16000,
      channels: 1,
      sample_format: "pcm_s16le",
    },
    output_audio_format: {
      sample_rate_hz: 24000,
      channels: 1,
      sample_format: "pcm_s16le",
    },
    capabilities: {
      values: {
        "media.playback.break": true,
        "media.playback.progress.diagnostic": true,
      },
    },
  });
}

async function waitForListener(socket, name) {
  for (let attempt = 0; attempt < 20; attempt += 1) {
    if (socket.listeners.has(name)) {
      return;
    }
    await new Promise((resolve) => setImmediate(resolve));
  }
  throw new Error(`listener ${name} was not registered`);
}

test("browser media smoke sends and plays PCM and clears playback on break", async () => {
  const socket = new FakeSocket();
  const nodes = new Map();
  const diagnostics = [];
  let now = 0;
  let captureConstraints;
  const track = {
    stopped: false,
    stop() { this.stopped = true; },
    getSettings() { return { echoCancellation: false }; },
  };
  const context = {
    state: "running",
    destination: {},
    audioWorklet: { async addModule() {} },
    createMediaStreamSource() { return { connect() {} }; },
    createGain() { return { gain: { value: 1 }, connect() {} }; },
    async resume() {},
    async close() { this.state = "closed"; },
  };
  const client = new VoicePatchMediaClient({
    webSocketFactory: () => socket,
    audioContextFactory: () => context,
    workletNodeFactory: (_context, name) => {
      const node = new FakeNode(name);
      nodes.set(name, node);
      return node;
    },
    mediaDevices: {
      async getUserMedia(constraints) {
        captureConstraints = constraints;
        return { getTracks: () => [track], getAudioTracks: () => [track] };
      },
    },
    now: () => now,
    onDiagnostics: (value) => diagnostics.push(value),
  });
  const connecting = client.connect("ws://localhost/v1/media");
  await waitForListener(socket, "open");
  socket.readyState = 1;
  socket.emit("open");
  socket.emit("message", { data: acceptedMessage() });
  await connecting;
  const capture = nodes.get("voicepatch-capture");
  const playback = nodes.get("voicepatch-playback");
  const capturedPcm = new ArrayBuffer(8);

  capture.port.onmessage({ data: { type: "pcm", pcm: capturedPcm } });
  const playbackPcm = new ArrayBuffer(12);
  socket.emit("message", { data: playbackPcm });
  now += 80;
  socket.emit("message", {
    data: JSON.stringify({ protocol_version: 1, type: "playback.break", sequence: 1 }),
  });
  now += 57;
  client.markInterruption();
  now += 11000;
  socket.emit("message", {
    data: JSON.stringify({ protocol_version: 1, type: "playback.break", sequence: 2 }),
  });
  playback.port.onmessage({
    data: {
      type: "stats",
      buffering: false,
      playedSampleCount: 6,
      bufferedSampleCount: 0,
      droppedSampleCount: 2,
      underrunCount: 1,
    },
  });
  await Promise.resolve();

  const controls = socket.sent
    .filter((message) => typeof message === "string")
    .map((message) => JSON.parse(message));
  assert.deepEqual(controls.map((message) => message.type), [
    "media.connect",
    "media.start",
    "playback.progress",
  ]);
  assert.equal(socket.sent.includes(capturedPcm), true);
  assert.equal(playback.port.messages[0].type, "append");
  assert.equal(playback.port.messages[1].type, "clear");
  assert.equal(diagnostics.at(-1).droppedSampleCount, 2);
  assert.equal(diagnostics.at(-1).receivedAudioFrameCount, 1);
  assert.equal(diagnostics.at(-1).receivedAudioBytes, 12);
  assert.equal(diagnostics.at(-1).playbackBuffering, false);
  assert.equal(captureConstraints.audio.echoCancellation, true);
  assert.equal(diagnostics.at(-1).microphoneEchoCancellation, false);
  assert.equal(diagnostics.at(-1).playbackBreakCount, 2);
  assert.equal(diagnostics.at(-1).markedInterruptionToBreakMs, -57);
  assert.equal(diagnostics.at(-1).events.at(-1).type, "playback.stats");
  assert.equal(
    diagnostics.at(-1).events.some((event) => event.type === "playback.break"),
    true,
  );
  assert.equal(diagnostics.at(-1).connectionState, "connected");
  assert.equal(diagnostics.at(-1).inputFormat.sample_rate_hz, 16000);
  assert.equal(diagnostics.at(-1).outputFormat.sample_rate_hz, 24000);

  await client.disconnect();

  assert.equal(track.stopped, true);
  assert.equal(context.state, "closed");
  assert.equal(client.status, "disconnected");
});

test("a break outside the manual measurement window stays unmatched", async () => {
  let now = 0;
  let diagnostics;
  const client = new VoicePatchMediaClient({
    mediaDevices: {},
    now: () => now,
    onDiagnostics: (value) => { diagnostics = value; },
  });
  client.setStatus("connected");

  client.markInterruption();
  now += 11000;
  await client.handleSocketMessage(JSON.stringify({ type: "playback.break", sequence: 1 }));

  assert.equal(diagnostics.playbackBreakCount, 1);
  assert.equal(diagnostics.markedInterruptionToBreakMs, null);
});
