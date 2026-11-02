// Isolated content script: relay only the fixed native decision operation.
(() => {
  const CHANNEL = 'figgie-native-v1';
  window.addEventListener('message', event => {
    const data = event.data;
    if (event.source !== window || event.origin !== location.origin || data?.channel !== CHANNEL || data.kind !== 'request') return;
    if (typeof data.id !== 'string' || data.id.length > 100 || !data.state) return;
    chrome.runtime.sendMessage({ type: CHANNEL, clientId: data.clientId, version: data.version, state: data.state }, response => {
      const error = chrome.runtime.lastError?.message;
      window.postMessage({ channel: CHANNEL, kind: 'response', id: data.id,
        ...(error ? { error, errorCode: "connection" } : response || { error: 'Local relay returned no response', errorCode: "connection" }) }, location.origin);
    });
  });
})();
