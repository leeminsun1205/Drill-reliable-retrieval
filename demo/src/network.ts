// Keep tunnel HTML/error pages out of the JSON/NDJSON parser.
export const API_HEADERS = { 'ngrok-skip-browser-warning': '1' };
export async function requireChatStream(response: Response): Promise<void> {
  const contentType = (response.headers.get('content-type') || '').toLowerCase();
  if (!response.ok) {
    if (contentType.includes('application/json')) {
      try {
        const body = await response.json();
        if (typeof body?.detail === 'string') throw new ApiResponseError(body.detail);
      } catch (error) { if (error instanceof ApiResponseError) throw error; }
    }
    throw new ApiResponseError(`Không kết nối được API (HTTP ${response.status}). Kiểm tra FastAPI đang chạy và địa chỉ Ngrok hiện tại, rồi thử lại.`);
  }
  if (!contentType.includes('application/x-ndjson')) {
    throw new ApiResponseError(contentType.includes('text/html')
      ? 'Đường dẫn API đang trả về trang HTML thay vì dữ liệu chat. Kiểm tra FastAPI, cổng và địa chỉ Ngrok đang dùng.'
      : 'Máy chủ trả về định dạng không đúng cho chat. Kiểm tra phiên bản backend và cấu hình đường dẫn /api/chat.');
  }
}
export class ApiResponseError extends Error {}
export function parseStreamEvent<T>(line: string): T {
  try {
    const event = JSON.parse(line);
    if (!event || typeof event !== 'object' || Array.isArray(event) || typeof event.type !== 'string') throw new Error();
    return event as T;
  } catch { throw new ApiResponseError('Luồng trả lời không đúng định dạng. Kết nối API có thể bị gián đoạn; kiểm tra FastAPI/Ngrok và thử lại.'); }
}
