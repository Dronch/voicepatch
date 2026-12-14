export class StreamingLinearResampler {
  constructor(sourceSampleRate, targetSampleRate) {
    if (sourceSampleRate <= 0 || targetSampleRate <= 0) {
      throw new RangeError("sample rates must be positive");
    }
    this.sourceSamplesPerOutput = sourceSampleRate / targetSampleRate;
    this.sourcePosition = 0;
    this.previousSample = null;
  }

  reset() {
    this.sourcePosition = 0;
    this.previousSample = null;
  }

  push(input) {
    if (input.length === 0) {
      return new Float32Array();
    }
    const offset = this.previousSample === null ? 0 : 1;
    const samples = new Float32Array(input.length + offset);
    if (this.previousSample !== null) {
      samples[0] = this.previousSample;
    }
    samples.set(input, offset);
    const remaining = samples.length - 1 - this.sourcePosition;
    const output = new Float32Array(
      remaining > 0 ? Math.ceil(remaining / this.sourceSamplesPerOutput) : 0,
    );
    let outputIndex = 0;
    while (this.sourcePosition < samples.length - 1) {
      const left = Math.floor(this.sourcePosition);
      const fraction = this.sourcePosition - left;
      output[outputIndex] = samples[left] + (samples[left + 1] - samples[left]) * fraction;
      outputIndex += 1;
      this.sourcePosition += this.sourceSamplesPerOutput;
    }
    this.sourcePosition -= samples.length - 1;
    this.previousSample = samples[samples.length - 1];
    return outputIndex === output.length ? output : output.slice(0, outputIndex);
  }
}

export class FloatRingBuffer {
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError("ring capacity must be a positive integer");
    }
    this.samples = new Float32Array(capacity);
    this.readIndex = 0;
    this.length = 0;
    this.droppedSamples = 0;
  }

  push(input) {
    let start = 0;
    if (input.length >= this.samples.length) {
      this.droppedSamples += this.length + input.length - this.samples.length;
      this.readIndex = 0;
      this.length = 0;
      start = input.length - this.samples.length;
    } else if (this.length + input.length > this.samples.length) {
      const overflow = this.length + input.length - this.samples.length;
      this.readIndex = (this.readIndex + overflow) % this.samples.length;
      this.length -= overflow;
      this.droppedSamples += overflow;
    }
    for (let index = start; index < input.length; index += 1) {
      const writeIndex = (this.readIndex + this.length) % this.samples.length;
      this.samples[writeIndex] = input[index];
      this.length += 1;
    }
  }

  read() {
    if (this.length === 0) {
      return null;
    }
    const sample = this.samples[this.readIndex];
    this.readIndex = (this.readIndex + 1) % this.samples.length;
    this.length -= 1;
    return sample;
  }

  clear() {
    this.readIndex = 0;
    this.length = 0;
  }
}

function encodePcmS16Le(samples) {
  const buffer = new ArrayBuffer(samples.length * 2);
  const view = new DataView(buffer);
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    const value = sample < 0 ? Math.round(sample * 32768) : Math.round(sample * 32767);
    view.setInt16(index * 2, value, true);
  }
  return buffer;
}

function decodePcmS16Le(buffer) {
  const view = new DataView(buffer);
  const samples = new Float32Array(buffer.byteLength / 2);
  for (let index = 0; index < samples.length; index += 1) {
    samples[index] = view.getInt16(index * 2, true) / 32768;
  }
  return samples;
}

export class VoicePatchCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const targetSampleRate = options.processorOptions.targetSampleRate;
    const chunkSamples = options.processorOptions.chunkSamples;
    this.resampler = new StreamingLinearResampler(sampleRate, targetSampleRate);
    this.chunkSamples = chunkSamples;
    this.pending = new Float32Array(chunkSamples);
    this.pendingLength = 0;
  }

  process(inputs, outputs) {
    const output = outputs[0]?.[0];
    if (output) {
      output.fill(0);
    }
    const input = inputs[0]?.[0];
    if (!input) {
      return true;
    }
    const resampled = this.resampler.push(input);
    for (const sample of resampled) {
      this.pending[this.pendingLength] = sample;
      this.pendingLength += 1;
      if (this.pendingLength === this.chunkSamples) {
        const pcm = encodePcmS16Le(this.pending);
        this.port.postMessage({ type: "pcm", pcm }, [pcm]);
        this.pendingLength = 0;
      }
    }
    return true;
  }
}

export class VoicePatchPlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const sourceSampleRate = options.processorOptions.sourceSampleRate;
    const capacityMs = options.processorOptions.capacityMs;
    const prebufferMs = options.processorOptions.prebufferMs ?? 60;
    this.sourceSampleRate = sourceSampleRate;
    this.resampler = new StreamingLinearResampler(sourceSampleRate, sampleRate);
    const capacitySamples = Math.ceil((sampleRate * capacityMs) / 1000);
    this.ring = new FloatRingBuffer(capacitySamples);
    this.prebufferSamples = Math.min(
      capacitySamples,
      Math.ceil((sampleRate * prebufferMs) / 1000),
    );
    this.buffering = true;
    this.playedSampleCount = 0;
    this.underrunCount = 0;
    this.samplesSinceStats = 0;
    this.port.onmessage = ({ data }) => this.handleMessage(data);
  }

  handleMessage(message) {
    if (message.type === "append") {
      this.ring.push(this.resampler.push(decodePcmS16Le(message.pcm)));
      if (this.buffering && this.ring.length >= this.prebufferSamples) {
        this.buffering = false;
      }
      return;
    }
    if (message.type === "clear") {
      this.ring.clear();
      this.resampler.reset();
      this.buffering = true;
      this.postStats();
    }
  }

  process(_inputs, outputs) {
    const output = outputs[0]?.[0];
    if (!output) {
      return true;
    }
    if (this.buffering) {
      output.fill(0);
      this.recordProcessedSamples(output.length);
      return true;
    }
    let missing = false;
    for (let index = 0; index < output.length; index += 1) {
      const sample = this.ring.read();
      if (sample === null) {
        output[index] = 0;
        missing = true;
      } else {
        output[index] = sample;
        this.playedSampleCount += 1;
      }
    }
    if (missing) {
      this.underrunCount += 1;
      this.buffering = true;
    }
    this.recordProcessedSamples(output.length);
    return true;
  }

  recordProcessedSamples(count) {
    this.samplesSinceStats += count;
    if (this.samplesSinceStats >= sampleRate / 4) {
      this.samplesSinceStats = 0;
      this.postStats();
    }
  }

  postStats() {
    const toSourceSamples = (count) => Math.floor((count * this.sourceSampleRate) / sampleRate);
    this.port.postMessage({
      type: "stats",
      buffering: this.buffering,
      playedSampleCount: toSourceSamples(this.playedSampleCount),
      bufferedSampleCount: toSourceSamples(this.ring.length),
      droppedSampleCount: toSourceSamples(this.ring.droppedSamples),
      underrunCount: this.underrunCount,
    });
  }
}

registerProcessor("voicepatch-capture", VoicePatchCaptureProcessor);
registerProcessor("voicepatch-playback", VoicePatchPlaybackProcessor);
