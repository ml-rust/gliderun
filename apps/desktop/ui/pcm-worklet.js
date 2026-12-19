// Same-origin AudioWorkletProcessor emitting ~20 ms mono PCM frames at the hardware sample rate.
class GlideRunPcmWorklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frameSamples = Math.max(128, Math.round(sampleRate * 0.02));
    this.buffer = new Float32Array(this.frameSamples);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0]?.[0];
    if (!input || input.length === 0) return true;

    let readIdx = 0;
    while (readIdx < input.length) {
      const remaining = this.frameSamples - this.offset;
      const toCopy = Math.min(remaining, input.length - readIdx);
      this.buffer.set(input.subarray(readIdx, readIdx + toCopy), this.offset);
      this.offset += toCopy;
      readIdx += toCopy;

      if (this.offset === this.frameSamples) {
        const chunk = this.buffer;
        this.port.postMessage({ samples: chunk, sampleRate }, [chunk.buffer]);
        this.buffer = new Float32Array(this.frameSamples);
        this.offset = 0;
      }
    }

    return true;
  }
}

registerProcessor("gliderun-pcm-worklet", GlideRunPcmWorklet);
