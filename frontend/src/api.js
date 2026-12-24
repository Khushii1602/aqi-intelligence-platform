
import axios from "axios";

export const API_URL =
  import.meta.env.VITE_API_URL ||
  "http://127.0.0.1:8000";

const api = axios.create({
  baseURL: API_URL,
  timeout: 180000,
  headers: {
    "Content-Type": "application/json",
  },
});

export const getHealth = async () =>
  (await api.get("/health")).data;

export const getAnalytics = async () =>
  (await api.get("/analytics")).data;

export const getForecast = async () =>
  (await api.get("/forecast")).data;

export const getModelInfo = async () =>
  (await api.get("/model-info")).data;

export const getModelComparison = async () =>
  (await api.get("/model-comparison")).data;

export const getFeatureImportance = async () =>
  (await api.get("/feature-importance")).data;

export const getTestPredictions = async () =>
  (await api.get("/test-predictions")).data;

export const getHistoricalData = async (
  limit = 365
) =>
  (await api.get("/historical", {
    params: { limit },
  })).data;

export const askAssistant = async (question) =>
  (await api.post("/chat", {
    question,
    top_k: 5,
  })).data;

export default api;
