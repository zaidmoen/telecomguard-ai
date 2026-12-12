import type { Dataset, Health, ModelType, Exploration, Experiment, SavedModel, Prediction, ModelCode } from "../types";

const base = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/+$/, "");

async function request<T>(endpoint: string, signal?: AbortSignal, body?: object): Promise<T> {
  const response = await fetch(base + endpoint, {
    method: body ? "POST" : "GET",
    headers: { Accept: "application/json", ...(body ? {"Content-Type": "application/json"} : {}) },
    body: body ? JSON.stringify(body) : undefined,
    signal,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || `API returned HTTP ${response.status}`);
  return data as T;
}

export const api = {
  health: (signal?: AbortSignal) => request<Health>("/health/", signal),
  datasets: (signal?: AbortSignal) => request<{ results: Dataset[] }>("/datasets/", signal),
  modelTypes: (signal?: AbortSignal) => request<{ results: ModelType[] }>("/model-types/", signal),
  exploration: (slug: string, signal?: AbortSignal) => request<Exploration>(`/datasets/${slug}/exploration/`, signal),
  experiments: (signal?: AbortSignal) => request<{ results: Experiment[] }>("/experiments/", signal),
  createExperiment: (dataset: string, algorithm: ModelCode) =>
    request<Experiment>("/experiments/", undefined, {dataset, algorithm}),
  train: (id: number) => request<Experiment>(`/experiments/${id}/train/`, undefined, {}),
  models: (signal?: AbortSignal) => request<{ results: SavedModel[] }>("/models/", signal),
  predict: (model_id: number, dataset: string, features: Record<string, string | number>) =>
    request<Prediction>("/predictions/", undefined, {model_id, dataset, features}),
};
