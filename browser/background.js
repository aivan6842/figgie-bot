const nativeRequests = new Map();
// Cross-origin localhost access belongs in the extension, not the game's page.
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message?.type !== 'figgie-native-v1') return;
  const allowed = sender.id === chrome.runtime.id &&
    /^https:\/\/(www\.)?figgie\.com\//.test(sender.url || '') && sender.frameId === 0;
  if (!allowed) { sendResponse({ error: 'Unrecognized Figgie page' }); return; }
  if (message.recording) {
    (async () => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 12000);
      try {
        const result = await fetch('http://127.0.0.1:8765/record', {
          method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Figgie-Bridge': '1' },
          body: JSON.stringify(message.recording), signal: controller.signal
        });
        const response = await result.json();
        sendResponse(result.ok ? response : { error: response.error, errorCode: result.status === 400 ? 'invalid' : 'connection' });
      } catch (error) {
        sendResponse({ error: error.message, errorCode: 'connection' });
      } finally {
        clearTimeout(timer);
      }
    })();
    return true;
  }
  if (typeof message.clientId !== 'string' || message.clientId.length > 100 ||
      !Number.isSafeInteger(message.version) || message.version < 1) {
    sendResponse({error:'Invalid native request identity'}); return;
  }
  const key = sender.tab?.id ?? sender.documentId ?? 'unknown';
  const previous = nativeRequests.get(key);
  if (previous?.clientId === message.clientId && previous.version >= message.version) {
    sendResponse({cancelled:true}); return;
  }
  previous?.controller.abort();
  const controller = new AbortController();
  const current = {controller, clientId:message.clientId, version:message.version};
  nativeRequests.set(key, current);
  (async () => {
    const timer = setTimeout(() => controller.abort(), 12000);
    let receivedHttp = false;
    try {
      const body = JSON.stringify({clientId:message.clientId, version:message.version, state:message.state});
      if (body.length > 65536) { sendResponse({error:'Market state exceeds size limit', errorCode:'strategy'}); return; }
      const result = await fetch('http://127.0.0.1:8765/decide', {
        method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Figgie-Bridge': '1' },
        body, signal: controller.signal
      });
      receivedHttp = true;
      const response = await result.json();
      if (response.cancelled) { sendResponse({cancelled:true}); return; }
      if (!result.ok) throw new Error(response.error || `Native bridge HTTP ${result.status}`);
      sendResponse(response);
    } catch (error) {
      if (nativeRequests.get(key) !== current) { sendResponse({cancelled:true}); return; }
      sendResponse({ error: `Local strategy: ${error.message}. Start uv run python -m figgie_bot in the repo.`, errorCode: receivedHttp ? "strategy" : "connection" });
    } finally {
      clearTimeout(timer);
      // Keep the last version so out-of-order messages cannot replace it.
    }
  })();
  return true;
});
