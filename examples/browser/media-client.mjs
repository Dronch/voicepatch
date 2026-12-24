const PROTOCOL_VERSION = 1;
const PCM_FORMAT = "pcm_s16le";
const DIAGNOSTIC_EVENT_CAPACITY = 100;
const LATE_INTERRUPTION_MARK_MS = 250;
const INTERRUPTION_BREAK_WINDOW_MS = 1000;

export class VoicePatchMediaClient {
  constructor(options = {}) {
    this.inputSampleRate = options.inputSampleRate ?? 16000;
    this.outputSampleRate = options.outputSampleRate ?? 24000;
    this.captureChunkMs = options.captureChunkMs ?? 20;
    this.playbackCapacityMs = options.playbackCapacityMs ?? 2000;
    this.playbackPrebufferMs = options.playbackPrebufferMs ?? 60;
    this.workletModuleUrl = options.workletModuleUrl ?? new URL(
      "./audio-worklets.mjs",
      import.meta.url,
    );
    this.webSocketFactory = options.webSocketFactory ?? ((url) => new WebSocket(url));
    this.audioContextFactory = options.audioContextFactory ?? (() => new AudioContext());
    this.workletNodeFactory = options.workletNodeFactory ?? (
      (context, name, nodeOptions) => new AudioWorkletNode(context, name, nodeOptions)
    );
    this.mediaDevices = options.mediaDevices ?? navigator.mediaDevices;
    this.now = options.now ?? (() => performance.now());
    this.onStatus = options.onStatus ?? (() => {});
    this.onDiagnostics = options.onDiagnostics ?? (() => {});
    this.socket = null;
    this.audioContext = null;
    this.mediaStream = null;
    this.captureNode = null;
    this.playbackNode = null;
    this.status = "disconnected";
    this.diagnosticStartedAtMs = this.now();
    this.lastAudioFrameAtMs = null;
    this.lastPlaybackSnapshot = null;
    this.lastPlaybackBreak = null;
    this.diagnostics = {
      connectionState: this.status,
      sessionId: null,
      inputFormat: null,
      outputFormat: null,
      microphoneEchoCancellation: null,
      playbackBreakCount: 0,
      interruptionMarkedAtMs: null,
      markedInterruptionToBreakMs: null,
      bufferedSampleCount: 0,
      droppedSampleCount: 0,
      underrunCount: 0,
      playbackBuffering: true,
      receivedAudioFrameCount: 0,
      receivedAudioBytes: 0,
      lastAudioFrameGapMs: null,
      maxAudioFrameGapMs: 0,
      events: [],
    };
  }

  async connect(url) {
    if (this.status !== "disconnected") {
      throw new Error("media client is already active");
    }
    this.resetDiagnostics();
    this.setStatus("preparing_audio");
    try {
      await this.prepareAudio();
      this.setStatus("connecting");
      await this.openSocket(url);
    } catch (error) {
      const socket = this.socket;
      if (socket && socket.readyState < 2) {
        socket.close(1000, "connection failed");
      }
      await this.releaseResources();
      this.setStatus("disconnected", "Connection failed; reconnect starts a new session.");
      throw error;
    }
  }

  async disconnect() {
    const socket = this.socket;
    if (socket?.readyState === 1) {
      socket.send(JSON.stringify({ protocol_version: PROTOCOL_VERSION, type: "media.stop" }));
      socket.close(1000, "client stopped");
    }
    await this.releaseResources();
    this.setStatus("disconnected", "Disconnected; reconnect starts a new session.");
  }

  async prepareAudio() {
    this.audioContext = this.audioContextFactory();
    const resumed = this.audioContext.resume();
    this.mediaStream = await this.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
      },
    });
    const echoCancellation = this.mediaStream.getAudioTracks()[0]?.getSettings?.().echoCancellation;
    this.diagnostics.microphoneEchoCancellation = echoCancellation ?? null;
    await this.audioContext.audioWorklet.addModule(this.workletModuleUrl);
    const captureChunkSamples = Math.round(
      (this.inputSampleRate * this.captureChunkMs) / 1000,
    );
    this.captureNode = this.workletNodeFactory(this.audioContext, "voicepatch-capture", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      channelCount: 1,
      channelCountMode: "explicit",
      processorOptions: {
        targetSampleRate: this.inputSampleRate,
        chunkSamples: captureChunkSamples,
      },
    });
    this.playbackNode = this.workletNodeFactory(this.audioContext, "voicepatch-playback", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [1],
      processorOptions: {
        sourceSampleRate: this.outputSampleRate,
        capacityMs: this.playbackCapacityMs,
        prebufferMs: this.playbackPrebufferMs,
      },
    });
    const microphone = this.audioContext.createMediaStreamSource(this.mediaStream);
    const mute = this.audioContext.createGain();
    mute.gain.value = 0;
    microphone.connect(this.captureNode);
    this.captureNode.connect(mute);
    mute.connect(this.audioContext.destination);
    this.playbackNode.connect(this.audioContext.destination);
    this.captureNode.port.onmessage = ({ data }) => this.handleCaptureMessage(data);
    this.playbackNode.port.onmessage = ({ data }) => this.handlePlaybackMessage(data);
    await resumed;
  }

  openSocket(url) {
    return new Promise((resolve, reject) => {
      const socket = this.webSocketFactory(url);
      this.socket = socket;
      socket.binaryType = "arraybuffer";
      let settled = false;
      const fail = (error) => {
        if (!settled) {
          settled = true;
          reject(error);
        }
      };
      socket.addEventListener("open", () => {
        if (this.socket !== socket) {
          return;
        }
        socket.send(JSON.stringify(this.connectRequest()));
        this.setStatus("waiting_for_backend");
      });
      socket.addEventListener("message", (event) => {
        if (this.socket !== socket) {
          return;
        }
        void this.handleSocketMessage(event.data).then((accepted) => {
          if (accepted && !settled) {
            settled = true;
            resolve();
          }
        }).catch(fail);
      });
      socket.addEventListener("error", () => fail(new Error("media WebSocket failed")));
      socket.addEventListener("close", () => {
        if (this.socket !== socket) {
          return;
        }
        if (!settled) {
          fail(new Error("media WebSocket closed before acceptance"));
          return;
        }
        void this.releaseResources();
        this.setStatus("disconnected", "Disconnected; reconnect starts a new session.");
      });
    });
  }

  connectRequest() {
    return {
      protocol_version: PROTOCOL_VERSION,
      type: "media.connect",
      input_audio_format: this.audioFormat(this.inputSampleRate),
      output_audio_format: this.audioFormat(this.outputSampleRate),
      capabilities: {
        required: { "media.playback.break": true },
        preferred: { "media.playback.progress.diagnostic": true },
      },
      transport_metadata: { client: "voicepatch-browser-example" },
    };
  }

  audioFormat(sampleRate) {
    return { sample_rate_hz: sampleRate, channels: 1, sample_format: PCM_FORMAT };
  }

  async handleSocketMessage(data) {
    if (data instanceof ArrayBuffer) {
      this.recordAudioFrame(data.byteLength);
      this.playbackNode?.port.postMessage({ type: "append", pcm: data }, [data]);
      return false;
    }
    const message = JSON.parse(data);
    if (message.type === "media.waiting") {
      this.setStatus("waiting_for_backend");
      return false;
    }
    if (message.type === "connection.rejected") {
      throw new Error(message.error?.message ?? "media connection rejected");
    }
    if (message.type === "playback.break") {
      this.diagnostics.playbackBreakCount += 1;
      const { atMs } = this.recordDiagnostic("playback.break", { sequence: message.sequence });
      this.lastPlaybackBreak = { atMs, frameCount: this.diagnostics.receivedAudioFrameCount };
      const markedAtMs = this.diagnostics.interruptionMarkedAtMs;
      if (markedAtMs !== null && this.diagnostics.markedInterruptionToBreakMs === null
          && atMs - markedAtMs <= INTERRUPTION_BREAK_WINDOW_MS) {
        this.diagnostics.markedInterruptionToBreakMs = roundedMilliseconds(atMs - markedAtMs);
      }
      this.playbackNode?.port.postMessage({ type: "clear" });
      this.emitDiagnostics();
      return false;
    }
    if (message.type !== "media.accepted") {
      return false;
    }
    this.assertFormat(message.input_audio_format, this.inputSampleRate, "input");
    this.assertFormat(message.output_audio_format, this.outputSampleRate, "output");
    this.diagnostics.sessionId = message.session_id;
    this.diagnostics.inputFormat = message.input_audio_format;
    this.diagnostics.outputFormat = message.output_audio_format;
    this.recordDiagnostic("media.accepted", {
      sessionId: message.session_id,
      inputSampleRateHz: message.input_audio_format.sample_rate_hz,
      outputSampleRateHz: message.output_audio_format.sample_rate_hz,
    });
    this.socket.send(JSON.stringify({ protocol_version: PROTOCOL_VERSION, type: "media.start" }));
    this.setStatus("connected");
    return true;
  }

  assertFormat(format, expectedSampleRate, direction) {
    if (
      format?.sample_rate_hz !== expectedSampleRate
      || format?.channels !== 1
      || format?.sample_format !== PCM_FORMAT
    ) {
      throw new Error(`server negotiated an unsupported ${direction} audio format`);
    }
  }

  handleCaptureMessage(message) {
    if (message.type === "pcm" && this.status === "connected" && this.socket?.readyState === 1) {
      this.socket.send(message.pcm);
    }
  }

  handlePlaybackMessage(message) {
    if (message.type !== "stats") {
      return;
    }
    this.diagnostics.playbackBuffering = message.buffering;
    this.diagnostics.bufferedSampleCount = message.bufferedSampleCount;
    this.diagnostics.droppedSampleCount = message.droppedSampleCount;
    this.diagnostics.underrunCount = message.underrunCount;
    const snapshot = [
      message.buffering,
      message.bufferedSampleCount,
      message.droppedSampleCount,
      message.underrunCount,
      this.diagnostics.receivedAudioFrameCount,
    ].join(":");
    if (snapshot !== this.lastPlaybackSnapshot) {
      this.lastPlaybackSnapshot = snapshot;
      this.recordDiagnostic("playback.stats", {
        buffering: message.buffering,
        bufferedSampleCount: message.bufferedSampleCount,
        droppedSampleCount: message.droppedSampleCount,
        underrunCount: message.underrunCount,
        receivedAudioFrameCount: this.diagnostics.receivedAudioFrameCount,
        lastAudioFrameGapMs: this.diagnostics.lastAudioFrameGapMs,
        maxAudioFrameGapMs: this.diagnostics.maxAudioFrameGapMs,
      });
    }
    this.emitDiagnostics();
    if (this.status === "connected" && this.socket?.readyState === 1) {
      this.socket.send(JSON.stringify({
        protocol_version: PROTOCOL_VERSION,
        type: "playback.progress",
        played_sample_count: message.playedSampleCount,
        buffered_sample_count: message.bufferedSampleCount,
        underrun_count: message.underrunCount,
      }));
    }
  }

  setStatus(status, detail = null) {
    this.status = status;
    this.diagnostics.connectionState = status;
    this.recordDiagnostic("connection.state", { state: status, detail });
    this.onStatus({ state: status, detail });
    this.emitDiagnostics();
  }

  emitDiagnostics() {
    this.onDiagnostics({
      ...this.diagnostics,
      events: this.diagnostics.events.map((event) => ({ ...event })),
    });
  }

  markInterruption() {
    if (this.status === "connected" && this.diagnostics.interruptionMarkedAtMs === null) {
      const { atMs } = this.recordDiagnostic("interruption.marked");
      this.diagnostics.interruptionMarkedAtMs = atMs;
      const lastBreak = this.lastPlaybackBreak;
      if (lastBreak && atMs - lastBreak.atMs <= LATE_INTERRUPTION_MARK_MS
          && lastBreak.frameCount === this.diagnostics.receivedAudioFrameCount) {
        this.diagnostics.markedInterruptionToBreakMs = roundedMilliseconds(lastBreak.atMs - atMs);
      }
      this.emitDiagnostics();
    }
  }

  resetDiagnostics() {
    this.diagnosticStartedAtMs = this.now();
    this.lastAudioFrameAtMs = null;
    this.lastPlaybackSnapshot = null;
    this.lastPlaybackBreak = null;
    this.diagnostics.sessionId = null;
    this.diagnostics.inputFormat = null;
    this.diagnostics.outputFormat = null;
    this.diagnostics.microphoneEchoCancellation = null;
    this.diagnostics.playbackBreakCount = 0;
    this.diagnostics.interruptionMarkedAtMs = null;
    this.diagnostics.markedInterruptionToBreakMs = null;
    this.diagnostics.bufferedSampleCount = 0;
    this.diagnostics.droppedSampleCount = 0;
    this.diagnostics.underrunCount = 0;
    this.diagnostics.playbackBuffering = true;
    this.diagnostics.receivedAudioFrameCount = 0;
    this.diagnostics.receivedAudioBytes = 0;
    this.diagnostics.lastAudioFrameGapMs = null;
    this.diagnostics.maxAudioFrameGapMs = 0;
    this.diagnostics.events = [];
  }

  recordAudioFrame(byteLength) {
    const receivedAtMs = this.now();
    const gapMs = this.lastAudioFrameAtMs === null
      ? null
      : receivedAtMs - this.lastAudioFrameAtMs;
    this.lastAudioFrameAtMs = receivedAtMs;
    this.diagnostics.receivedAudioFrameCount += 1;
    this.diagnostics.receivedAudioBytes += byteLength;
    this.diagnostics.lastAudioFrameGapMs = roundedMilliseconds(gapMs);
    if (gapMs !== null) {
      this.diagnostics.maxAudioFrameGapMs = Math.max(
        this.diagnostics.maxAudioFrameGapMs,
        roundedMilliseconds(gapMs),
      );
    }
    if (gapMs === null) {
      this.recordDiagnostic("audio.started", { byteLength });
    } else if (gapMs > 100) {
      this.recordDiagnostic("audio.resumed", {
        gapMs: roundedMilliseconds(gapMs),
        byteLength,
      });
    }
  }

  recordDiagnostic(type, fields = {}) {
    const event = {
      atMs: roundedMilliseconds(this.now() - this.diagnosticStartedAtMs),
      type,
      ...fields,
    };
    this.diagnostics.events.push(event);
    if (this.diagnostics.events.length > DIAGNOSTIC_EVENT_CAPACITY) {
      this.diagnostics.events.shift();
    }
    return event;
  }

  async releaseResources() {
    this.socket = null;
    this.captureNode?.port.close();
    this.playbackNode?.port.close();
    this.captureNode = null;
    this.playbackNode = null;
    for (const track of this.mediaStream?.getTracks() ?? []) {
      track.stop();
    }
    this.mediaStream = null;
    const audioContext = this.audioContext;
    this.audioContext = null;
    if (audioContext && audioContext.state !== "closed") {
      await audioContext.close();
    }
  }
}

function roundedMilliseconds(value) {
  return value === null ? null : Math.round(value * 10) / 10;
}
