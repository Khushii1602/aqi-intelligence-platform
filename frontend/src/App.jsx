
import { useState, useEffect, useRef } from "react";

import {
  Wind,
  LayoutDashboard,
  ChartNoAxesCombined,
  CloudSun,
  Brain,
  Bot,
  Activity,
  Send,
  Database,
  TrendingUp,
  RefreshCw,
  AlertCircle,
  CheckCircle2,
  Clock,
  Menu,
  X,
  ExternalLink,
} from "lucide-react";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  Cell,
} from "recharts";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  API_URL,
  getHealth,
  getAnalytics,
  getForecast,
  getModelInfo,
  getModelComparison,
  getFeatureImportance,
  getTestPredictions,
  askAssistant,
} from "./api";

import "./App.css";

const navigation = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Analytics", icon: ChartNoAxesCombined },
  { name: "Forecast", icon: CloudSun },
  { name: "Explainability", icon: Brain },
  { name: "AI Assistant", icon: Bot },
  { name: "System Status", icon: Activity },
];

const categoryColors = {
  Good: "#22c55e",
  Satisfactory: "#84cc16",
  Moderate: "#eab308",
  Poor: "#f97316",
  "Very Poor": "#ef4444",
  Severe: "#a855f7",
};

const suggestions = [
  "Compare the most polluted and least polluted months.",
  "Why was Random Forest selected?",
  "Explain the forecast for January 1, 2025 using SHAP.",
  "What are the limitations of this project?",
];

const formatNumber = (value, digits = 2) =>
  value === null || value === undefined
    ? "—"
    : Number(value).toFixed(digits);

const tooltipStyle = {
  backgroundColor: "#172236",
  border: "1px solid #334155",
  borderRadius: "10px",
  color: "#e2e8f0",
};

function MetricCard({
  label,
  value,
  subtitle,
  icon: Icon,
  color = "#38bdf8",
}) {
  return (
    <div className="metric-card">
      <div className="metric-header">
        <span>{label}</span>
        {Icon && <Icon size={21} color={color} />}
      </div>

      <div className="metric-value" style={{ color }}>
        {value}
      </div>

      <div className="muted">{subtitle}</div>
    </div>
  );
}

function Panel({ title, subtitle, children }) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      {subtitle && <p className="muted">{subtitle}</p>}
      {children}
    </section>
  );
}

function TrendChart({ data = [] }) {
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data}>
          <CartesianGrid
            stroke="#263449"
            strokeDasharray="3 3"
          />
          <XAxis
            dataKey="month"
            stroke="#94a3b8"
            tick={{ fontSize: 11 }}
            minTickGap={25}
          />
          <YAxis stroke="#94a3b8" />
          <Tooltip contentStyle={tooltipStyle} />
          <Line
            type="monotone"
            dataKey="average_aqi"
            name="Average AQI"
            stroke="#38bdf8"
            strokeWidth={2.5}
            dot={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function MonthlyChart({ data = [] }) {
  return (
    <div className="chart">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data}>
          <CartesianGrid
            stroke="#263449"
            strokeDasharray="3 3"
          />
          <XAxis
            dataKey="MONTH_NAME"
            stroke="#94a3b8"
            tickFormatter={(value) => value?.slice(0, 3)}
          />
          <YAxis stroke="#94a3b8" />
          <Tooltip contentStyle={tooltipStyle} />
          <Bar
            dataKey="mean"
            name="Average AQI"
            radius={[5, 5, 0, 0]}
          >
            {data.map((item, index) => (
              <Cell
                key={index}
                fill={
                  item.mean > 300
                    ? "#ef4444"
                    : item.mean > 200
                    ? "#f97316"
                    : item.mean > 100
                    ? "#eab308"
                    : "#84cc16"
                }
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function CategoryDistribution({ data = {} }) {
  const total = Object.values(data).reduce(
    (sum, value) => sum + value,
    0
  );

  return (
    <div className="distribution">
      {Object.entries(categoryColors).map(
        ([category, color]) => {
          const count = data[category] || 0;
          const percentage = total
            ? (count / total) * 100
            : 0;

          return (
            <div className="distribution-item" key={category}>
              <div className="spread">
                <span>{category}</span>
                <span>
                  {count} days · {percentage.toFixed(1)}%
                </span>
              </div>
              <div className="progress-track">
                <div
                  style={{
                    width: `${percentage}%`,
                    background: color,
                  }}
                />
              </div>
            </div>
          );
        }
      )}
    </div>
  );
}

function Overview({ analytics, forecast, model }) {
  const mae = model?.test_metrics?.MAE;
  const baseline = model?.baseline_test_metrics?.MAE;

  const improvement =
    baseline && mae !== undefined
      ? ((baseline - mae) / baseline) * 100
      : null;

  return (
    <>
      <div className="metrics-grid">
        <MetricCard
          label="Historical forecast"
          value={formatNumber(forecast?.predicted_aqi)}
          subtitle={`${forecast?.category || "—"} · ${
            forecast?.forecast_date || "—"
          }`}
          icon={CloudSun}
          color="#eab308"
        />

        <MetricCard
          label="Average AQI"
          value={formatNumber(analytics?.average_aqi)}
          subtitle="Historical dataset"
          icon={Wind}
          color="#fb923c"
        />

        <MetricCard
          label="Model R²"
          value={formatNumber(model?.test_metrics?.R2, 4)}
          subtitle={model?.model_name || "—"}
          icon={Brain}
        />

        <MetricCard
          label="MAE improvement"
          value={
            improvement === null
              ? "—"
              : `${improvement.toFixed(2)}%`
          }
          subtitle="Over persistence baseline"
          icon={TrendingUp}
          color="#4ade80"
        />
      </div>

      <div className="notice">
        <AlertCircle size={20} />
        <span>
          This platform uses historical observations from{" "}
          {analytics?.start_date || "2021"} to{" "}
          {analytics?.end_date || "2024"}.
          Forecasts are not live AQI measurements.
        </span>
      </div>

      <Panel
        title="Historical AQI trends"
        subtitle="Monthly average air quality index"
      >
        <TrendChart data={analytics?.monthly_trends} />
      </Panel>

      <div className="two-columns">
        <Panel title="Seasonal pollution patterns">
          <MonthlyChart data={analytics?.monthly_statistics} />
        </Panel>

        <Panel title="AQI category distribution">
          <CategoryDistribution
            data={analytics?.category_distribution}
          />
        </Panel>
      </div>
    </>
  );
}

function Analytics({ data }) {
  return (
    <>
      <div className="metrics-grid">
        <MetricCard
          label="Historical records"
          value={data?.total_records ?? "—"}
          icon={Database}
        />
        <MetricCard
          label="Maximum AQI"
          value={formatNumber(data?.maximum_aqi, 0)}
          color="#ef4444"
        />
        <MetricCard
          label="Minimum AQI"
          value={formatNumber(data?.minimum_aqi, 0)}
          color="#22c55e"
        />
        <MetricCard
          label="Median AQI"
          value={formatNumber(data?.median_aqi)}
        />
      </div>

      <Panel title="Monthly AQI comparison">
        <MonthlyChart data={data?.monthly_statistics} />
      </Panel>

      <div className="two-columns">
        <Panel title="Yearly statistics">
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Year</th>
                  <th>Mean</th>
                  <th>Min</th>
                  <th>Max</th>
                </tr>
              </thead>
              <tbody>
                {data?.yearly_statistics?.map((item) => (
                  <tr key={item.YEAR}>
                    <td>{item.YEAR}</td>
                    <td>{item.mean}</td>
                    <td>{item.min}</td>
                    <td>{item.max}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel title="Pollutant correlations">
          <div className="distribution">
            {Object.entries(
              data?.pollutant_correlations || {}
            ).map(([name, value]) => (
              <div key={name}>
                <div className="spread">
                  <span>{name}</span>
                  <span>{formatNumber(value, 4)}</span>
                </div>
                <div className="progress-track">
                  <div
                    style={{
                      width: `${Math.abs(value) * 100}%`,
                      background:
                        value >= 0 ? "#38bdf8" : "#f97316",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
          <p className="muted">
            Correlation does not establish causation.
          </p>
        </Panel>
      </div>

      <Panel title="Extreme pollution days">
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>AQI</th>
            </tr>
          </thead>
          <tbody>
            {data?.extreme_pollution_days?.map((item) => (
              <tr key={item.DATE}>
                <td>{item.DATE}</td>
                <td style={{ color: "#ef4444" }}>
                  {item.AQI}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Panel>
    </>
  );
}

function Forecast({ data }) {
  const contributions =
    data?.explanation?.top_contributions || [];

  return (
    <>
      <div className="notice">
        <AlertCircle size={20} />
        <span>
          Historical-data forecast. Not a live prediction.
        </span>
      </div>

      <div className="forecast-hero">
        <CloudSun size={52} color="#38bdf8" />

        <p>Predicted Air Quality Index</p>

        <div
          className="forecast-number"
          style={{
            color:
              categoryColors[data?.category] || "#38bdf8",
          }}
        >
          {formatNumber(data?.predicted_aqi)}
        </div>

        <h2>{data?.category}</h2>
        <p>Forecast date: {data?.forecast_date}</p>
        <p className="muted">
          Observations through {data?.history_end_date}
        </p>
      </div>

      <div className="metrics-grid">
        <MetricCard
          label="Forecast model"
          value={data?.model || "—"}
        />
        <MetricCard
          label="Forecast horizon"
          value={`${data?.forecast_horizon_days ?? "—"} day`}
        />
        <MetricCard
          label="Input features"
          value={data?.feature_count ?? "—"}
        />
        <MetricCard
          label="SHAP base value"
          value={formatNumber(data?.explanation?.base_value)}
        />
      </div>

      <Panel
        title="Local SHAP explanation"
        subtitle="How individual features influence this forecast"
      >
        <div className="chart tall-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={contributions}
              layout="vertical"
              margin={{ left: 35, right: 20 }}
            >
              <CartesianGrid stroke="#263449" />
              <XAxis type="number" stroke="#94a3b8" />
              <YAxis
                type="category"
                dataKey="feature"
                width={140}
                stroke="#94a3b8"
                tick={{ fontSize: 11 }}
              />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar dataKey="contribution" name="SHAP value">
                {contributions.map((item, index) => (
                  <Cell
                    key={index}
                    fill={
                      item.contribution >= 0
                        ? "#f97316"
                        : "#38bdf8"
                    }
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="muted">
          Positive values increase the model prediction;
          negative values decrease it. These are model
          explanations, not causal effects.
        </p>
      </Panel>
    </>
  );
}

function Explainability({ importance, predictions, model, comparison }) {
  const features = (importance?.features || []).map(
    (item) => ({
      feature: item.feature ?? item.Feature,
      importance:
        item.mean_abs_shap ??
        item.mean_absolute_shap ??
        item.mean_abs_shap_value ??
        item.importance ??
        item.Importance ??
        Object.values(item).find(
          (value) => typeof value === "number"
        ),
    })
  );

  return (
    <>
      <div className="metrics-grid">
        <MetricCard
          label="Test MAE"
          value={formatNumber(model?.test_metrics?.MAE)}
        />
        <MetricCard
          label="Test RMSE"
          value={formatNumber(model?.test_metrics?.RMSE)}
        />
        <MetricCard
          label="Test R²"
          value={formatNumber(model?.test_metrics?.R2, 4)}
        />
        <MetricCard
          label="Feature count"
          value={model?.feature_count ?? "—"}
        />
      </div>

      <Panel title="Global SHAP feature importance">
        <div className="chart tall-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={features}
              layout="vertical"
              margin={{ left: 20, right: 20 }}
            >
              <CartesianGrid stroke="#263449" />
              <XAxis type="number" stroke="#94a3b8" />
              <YAxis
                type="category"
                dataKey="feature"
                width={150}
                stroke="#94a3b8"
                tick={{ fontSize: 11 }}
              />
              <Tooltip contentStyle={tooltipStyle} />
              <Bar
                dataKey="importance"
                name="Mean absolute SHAP"
                fill="#818cf8"
                radius={[0, 4, 4, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>

      <Panel
        title="Actual versus predicted AQI"
        subtitle="Chronological held-out test dataset"
      >
        <div className="chart">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={predictions?.predictions || []}>
              <CartesianGrid stroke="#263449" />
              <XAxis
                dataKey="DATE"
                stroke="#94a3b8"
                minTickGap={40}
                tick={{ fontSize: 10 }}
              />
              <YAxis stroke="#94a3b8" />
              <Tooltip contentStyle={tooltipStyle} />
              <Legend />
              <Line
                dataKey="ACTUAL_AQI"
                name="Actual AQI"
                stroke="#38bdf8"
                dot={false}
              />
              <Line
                dataKey="PREDICTED_AQI"
                name="Predicted AQI"
                stroke="#f97316"
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </Panel>

      <Panel title="Model comparison — validation set">
        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>R²</th>
              </tr>
            </thead>
            <tbody>
              {comparison?.models?.map((item, index) => (
                <tr key={index}>
                  <td>{item.Model}</td>
                  <td>{formatNumber(item.MAE)}</td>
                  <td>{formatNumber(item.RMSE)}</td>
                  <td>{formatNumber(item.R2, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          R² measures explained variance, not classification
          accuracy.
        </p>
      </Panel>
    </>
  );
}

function Assistant() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function sendMessage(text) {
    const input = text.trim();

    if (!input || loading) return;

    setMessages((previous) => [
      ...previous,
      { role: "user", content: input },
    ]);

    setQuestion("");
    setLoading(true);

    try {
      const result = await askAssistant(input);

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: result.answer,
          metadata: result,
        },
      ]);
    } catch (error) {
      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content:
            "Unable to complete the request. Check the backend connection and try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <section className="chat-panel">
      <div className="chat-header">
        <div className="bot-avatar">
          <Bot size={27} />
        </div>
        <div>
          <h2>AQI Intelligence Assistant</h2>
          <p className="muted">
            Hybrid RAG · Groq · Analytics tools
          </p>
        </div>
        <button
          className="icon-button"
          disabled={loading}
          onClick={() => setMessages([])}
          title="Clear conversation"
        >
          <RefreshCw size={19} />
        </button>
      </div>

      <div className="chat-messages">
        {messages.length === 0 && (
          <div className="welcome">
            <Bot size={54} color="#38bdf8" />
            <h2>How can I help you?</h2>
            <p className="muted">
              Explore historical air quality, model predictions,
              SHAP explanations and environmental analytics.
            </p>

            <div className="suggestions">
              {suggestions.map((item) => (
                <button
                  key={item}
                  onClick={() => sendMessage(item)}
                >
                  {item}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message, index) => (
          <div
            className={`message ${message.role}`}
            key={index}
          >
            <div className="message-label">
              {message.role === "user"
                ? "You"
                : "AQI Assistant"}
            </div>

            <div className="markdown">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {message.content}
              </ReactMarkdown>
            </div>

            {message.metadata && (
              <div className="response-metadata">
                <div className="tags">
                  <span>{message.metadata.route}</span>
                  <span>{message.metadata.retrieval_method}</span>
                  <span>
                    {message.metadata.timing?.total_seconds}s
                  </span>
                </div>

                {message.metadata.tools_used?.length > 0 && (
                  <details>
                    <summary>Analytics tools executed</summary>
                    {message.metadata.tools_used.map((tool) => (
                      <p key={tool}>{tool}</p>
                    ))}
                  </details>
                )}

                <details>
                  <summary>Evidence and sources</summary>

                  {message.metadata.sources
                    ?.filter((source) => source.cited)
                    .map((source) => (
                      <p key={source.citation_id}>
                        [{source.citation_id}] {source.source}
                        {source.rrf_score != null &&
                          ` · RRF ${source.rrf_score}`}
                      </p>
                    ))}

                  {!message.metadata.sources?.some(
                    (source) => source.cited
                  ) && <p>No explicit citations.</p>}
                </details>

                {message.metadata.invalid_citations?.length > 0 && (
                  <p className="error-text">
                    Warning: unverified citation IDs.
                  </p>
                )}
              </div>
            )}
          </div>
        ))}

        {loading && (
          <div className="thinking">
            <RefreshCw className="spin" size={18} />
            Retrieving evidence and generating response...
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      <form
        className="chat-input"
        onSubmit={(event) => {
          event.preventDefault();
          sendMessage(question);
        }}
      >
        <input
          value={question}
          maxLength={2000}
          onChange={(event) =>
            setQuestion(event.target.value)
          }
          placeholder="Ask about AQI, forecasts or model performance..."
        />

        <button
          type="submit"
          disabled={loading || !question.trim()}
        >
          <Send size={19} />
        </button>
      </form>

      <p className="chat-disclaimer">
        AI responses may contain errors. Verify important
        information against the cited evidence.
      </p>
    </section>
  );
}

function SystemStatus({ health, model }) {
  return (
    <>
      <Panel title="Backend services">
        {Object.entries(health || {}).map(([key, value]) => (
          <div className="status-row" key={key}>
            <span>{key.replaceAll("_", " ")}</span>
            <span>
              {value === true ? (
                <CheckCircle2 color="#22c55e" size={19} />
              ) : value === false ? (
                <Clock color="#eab308" size={19} />
              ) : (
                String(value)
              )}
            </span>
          </div>
        ))}
        <p className="muted">
          The RAG assistant initializes on the first chat request.
        </p>
      </Panel>

      <Panel title="Machine learning metadata">
        <pre>{JSON.stringify(model, null, 2)}</pre>
      </Panel>

      <Panel title="API documentation">
        <a
          href={`${API_URL}/docs`}
          target="_blank"
          rel="noreferrer"
          className="external-link"
        >
          Open Swagger documentation
          <ExternalLink size={17} />
        </a>
      </Panel>
    </>
  );
}

export default function App() {
  const [page, setPage] = useState("Overview");
  const [mobileMenu, setMobileMenu] = useState(false);
  const [data, setData] = useState({});
  const [loading, setLoading] = useState(true);
  const [errors, setErrors] = useState([]);

  async function loadData() {
    setLoading(true);
    setErrors([]);

    const requests = {
      health: getHealth,
      analytics: getAnalytics,
      forecast: getForecast,
      model: getModelInfo,
      comparison: getModelComparison,
      importance: getFeatureImportance,
      predictions: getTestPredictions,
    };

    const entries = Object.entries(requests);

    const results = await Promise.allSettled(
      entries.map(([, request]) => request())
    );

    const nextData = {};
    const failed = [];

    results.forEach((result, index) => {
      const key = entries[index][0];

      if (result.status === "fulfilled") {
        nextData[key] = result.value;
      } else {
        failed.push(key);
      }
    });

    setData(nextData);
    setErrors(failed);
    setLoading(false);
  }

  useEffect(() => {
    loadData();
  }, []);

  const connected = data.health?.status === "healthy";

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenu ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-icon">
            <Wind size={28} />
          </div>
          <div>
            <h2>AQI Intelligence</h2>
            <span>Environmental AI</span>
          </div>
        </div>

        <nav>
          {navigation.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={page === name ? "active" : ""}
              onClick={() => {
                setPage(name);
                setMobileMenu(false);
              }}
            >
              <Icon size={20} />
              {name}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span className="muted">Powered by</span>
          <p>Random Forest · SHAP</p>
          <p>FAISS · BM25 · Groq</p>
          <span className="muted">Version 2.0</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <button
            className="mobile-toggle icon-button"
            onClick={() => setMobileMenu(!mobileMenu)}
          >
            {mobileMenu ? <X /> : <Menu />}
          </button>

          <div className="page-heading">
            <h1>{page}</h1>
            <p>Air quality analytics and explainable AI</p>
          </div>

          <div className="header-actions">
            <span
              className={`connection ${
                connected ? "connected" : "disconnected"
              }`}
            >
              <span className="status-dot" />
              {connected ? "API connected" : "API offline"}
            </span>

            <button
              className="icon-button"
              onClick={loadData}
              disabled={loading}
              title="Refresh dashboard"
            >
              <RefreshCw
                size={20}
                className={loading ? "spin" : ""}
              />
            </button>
          </div>
        </header>

        {errors.length > 0 && (
          <div className="notice error-notice">
            <AlertCircle size={20} />
            Failed to load: {errors.join(", ")}.
            Check the backend server.
          </div>
        )}

        {loading && page !== "AI Assistant" ? (
          <div className="loading-screen">
            <RefreshCw className="spin" size={30} />
            Loading intelligence platform...
          </div>
        ) : (
          <>
            {page === "Overview" && (
              <Overview
                analytics={data.analytics}
                forecast={data.forecast}
                model={data.model}
              />
            )}

            {page === "Analytics" && (
              <Analytics data={data.analytics} />
            )}

            {page === "Forecast" && (
              <Forecast data={data.forecast} />
            )}

            {page === "Explainability" && (
              <Explainability
                importance={data.importance}
                predictions={data.predictions}
                model={data.model}
                comparison={data.comparison}
              />
            )}

            {page === "System Status" && (
              <SystemStatus
                health={data.health}
                model={data.model}
              />
            )}
          </>
        )}

        <div
          style={{
            display: page === "AI Assistant" ? "block" : "none",
          }}
        >
          <Assistant />
        </div>

        <footer className="footer">
          AQI Intelligence Platform · Historical Data &
          Explainable Machine Learning
        </footer>
      </main>
    </div>
  );
}
