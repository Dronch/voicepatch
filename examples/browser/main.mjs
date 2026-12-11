import { VoicePatchMediaClient } from "./media-client.mjs";

const connectButton = document.querySelector("#connect");
const disconnectButton = document.querySelector("#disconnect");
const endpointInput = document.querySelector("#endpoint");
const statusOutput = document.querySelector("#status");
const diagnosticsOutput = document.querySelector("#diagnostics");

const client = new VoicePatchMediaClient({
  onStatus: ({ state, detail }) => {
    statusOutput.textContent = detail ? `${state}: ${detail}` : state;
    connectButton.disabled = state !== "disconnected";
    disconnectButton.disabled = state === "disconnected";
  },
  onDiagnostics: (diagnostics) => {
    diagnosticsOutput.textContent = JSON.stringify(diagnostics, null, 2);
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
