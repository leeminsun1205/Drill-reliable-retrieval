import test from 'node:test';
import assert from 'node:assert/strict';
import { API_HEADERS, requireChatStream, parseStreamEvent } from '../.test-build/network.js';

test('API requests carry the documented ngrok warning header', () => {
  assert.equal(API_HEADERS['ngrok-skip-browser-warning'], '1');
});
for (const status of [200, 404, 502, 503]) {
  test(`HTML response HTTP ${status} becomes an actionable error, not raw JSON parse failure`, async () => {
    const response = new Response('<!DOCTYPE html><html>secret upstream detail</html>', { status, headers: { 'Content-Type': 'text/html' } });
    await assert.rejects(requireChatStream(response), error => {
      assert.ok(error.message.includes('API'));
      assert.ok(error.message.includes('Ngrok'));
      assert.ok(!error.message.includes('Unexpected token') && !error.message.includes('secret'));
      return true;
    });
  });
}
test('JSON API errors retain the backend actionable detail', async () => {
  await assert.rejects(requireChatStream(new Response('{"detail":"Pipeline chưa sẵn sàng"}', { status: 503, headers: { 'Content-Type': 'application/json' } })), /Pipeline chưa sẵn sàng/);
});
test('broken JSON error bodies have an HTTP fallback', async () => {
  await assert.rejects(requireChatStream(new Response('<html>', { status: 502, headers: { 'Content-Type': 'application/json' } })), /HTTP 502/);
});
test('NDJSON stream accepted; unexpected successful JSON rejected', async () => {
  await requireChatStream(new Response('', { headers: { 'Content-Type': 'application/x-ndjson; charset=utf-8' } }));
  await assert.rejects(requireChatStream(new Response('{}', { headers: { 'Content-Type': 'application/json' } })), /định dạng/);
});
test('malformed stream events get a friendly message, never HTML contents', () => {
  for (const text of ['<!DOCTYPE html>', 'null', '[]', '{', '{}']) assert.throws(() => parseStreamEvent(text), /Luồng trả lời không đúng định dạng/);
  assert.deepEqual(parseStreamEvent('{"type":"done"}'), { type: 'done' });
});
