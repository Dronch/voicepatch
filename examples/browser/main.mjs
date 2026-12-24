import { VoicePatchMediaClient } from "./media-client.mjs";

const connectButton = document.querySelector("#connect");
const disconnectButton = document.querySelector("#disconnect");
const endpointInput = document.querySelector("#endpoint");
const statusOutput = document.querySelector("#status");
const diagnosticsOutput = document.querySelector("#diagnostics");
const interruptionButton = document.querySelector("#mark-interruption");
const copyButton = document.querySelector("#copy-diagnostics");
const copyStatus = document.querySelector("#copy-status");

const settings = new URLSearchParams(window.location.search);
endpointInput.value = settings.get("endpoint") ?? endpointInput.value;

const client = new VoicePatchMediaClient({
  onStatus: ({ state, detail }) => {
    statusOutput.textContent = detail ? `${state}: ${detail}` : state;
    connectButton.disabled = state !== "disconnected";
    disconnectButton.disabled = state === "disconnected";
    if (state === "preparing_audio") {
      copyStatus.textContent = "";
    }
  },
  onDiagnostics: (diagnostics) => {
    diagnosticsOutput.textContent = JSON.stringify(diagnostics, null, 2);
    copyButton.disabled = false;
    interruptionButton.disabled = diagnostics.connectionState !== "connected"
      || diagnostics.interruptionMarkedAtMs !== null;
  },
});

connectButton.addEventListener("click", async () => {
  connectButton.disabled = true;
  try {
    await client.connect(endpointInput.value);
  } catch (error) {
    statusOutput.textContent = `error: ${error.message}`;
  }
});

disconnectButton.addEventListener("click", () => {
  void client.disconnect();
});

interruptionButton.addEventListener("click", () => client.markInterruption());

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(diagnosticsOutput.textContent);
    copyStatus.textContent = "Copied.";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(diagnosticsOutput);
    selection.removeAllRanges();
    selection.addRange(range);
    copyStatus.textContent = "Clipboard unavailable. Press Ctrl+C or Command+C.";
  }
});
