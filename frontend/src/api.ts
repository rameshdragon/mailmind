export const BACKEND = import.meta.env.VITE_BACKEND_URL || "http://localhost:8000";

export async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${BACKEND}${path}`, {
    credentials: "include",
    ...(options || {}),
  });

  if (!response.ok) {
    throw new Error(await response.text());
  }

  return response.json() as Promise<T>;
}
