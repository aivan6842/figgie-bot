// Isolated content script: relay the fixed local bridge operations.
(() => {
  const CHANNEL = 'figgie-native-v1';
  window.addEventListener('message', event => {
    const data = event.data;
    if (event.source !== window || event.origin !== location.origin || data?.channel !== CHANNEL || !['request', 'record'].includes(data.kind)) return;
    if (typeof data.id !== 'string' || data.id.length > 100 || !(data.kind === 'record' ? data.recording : data.state)) return;
    const message = data.kind === 'record'
      ? { type: CHANNEL, recording: data.recording }
      : { type: CHANNEL, clientId: data.clientId, version: data.version, state: data.state };
    chrome.runtime.sendMessage(message, response => {
      const error = chrome.runtime.lastError?.message;
      window.postMessage({ channel: CHANNEL, kind: 'response', id: data.id,
        ...(error ? { error, errorCode: "connection" } : response || { error: 'Local relay returned no response', errorCode: "connection" }) }, location.origin);
    });
  });
})();
