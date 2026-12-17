export function rawJsonDataUrl(text: string): string {
  return "data:application/json;charset=utf-8," + encodeURIComponent(text);
}

export function jsonDataUrl(value: unknown): string {
  return rawJsonDataUrl(JSON.stringify(value, null, 2));
}
