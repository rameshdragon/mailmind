import { useEffect, useMemo, useRef, useState } from "react";
import { apiFetch } from "../api";
import type {
  AuthUser,
  EmailDetail,
  EmailsResponse,
  EmailSummary,
  SearchResponse,
  StatsSummary,
} from "../types";
import logoUrl from "../../logo.png";

// Status config — keyed by sub_status value returned from the pipeline
const STATUS_CFG: Record<string, { color: string; bg: string; dot: string }> = {
  Rejected:         { color: "#5f6368", bg: "#f1f3f4", dot: "#9aa0a6" },
  Offer:            { color: "#137333", bg: "#e6f4ea", dot: "#34a853" },
  Interview:        { color: "#1a73e8", bg: "#e8f0fe", dot: "#1a73e8" },
  Assessment:       { color: "#c5221f", bg: "#fce8e6", dot: "#ea4335" },
  Waiting:          { color: "#b06000", bg: "#fef7e0", dot: "#fbbc04" },
  "Action Required":{ color: "#a50e0e", bg: "#fce8e6", dot: "#d93025" },
  "Needs Review":   { color: "#7b1fa2", bg: "#f3e8fd", dot: "#a142f4" },
};

const SIDEBAR_TREE = [
  { key: "all",               label: "All Jobs",        subs: null },
  {
    key: "status",
    label: "By Status",
    subs: [
      { key: "s:Interview",        label: "Interviews"      },
      { key: "s:Offer",            label: "Offers"          },
      { key: "s:Assessment",       label: "Assessments"     },
      { key: "s:Action Required",  label: "Action Required" },
      { key: "s:Waiting",          label: "Waiting"         },
      { key: "s:Rejected",         label: "Rejected"        },
      { key: "s:Needs Review",     label: "Needs Review"    },
    ],
  },
];

const QUICK_FILTERS = [
  { key: "filter:action",  label: "Needs Action" },
  { key: "filter:unread",  label: "Unread"       },
  { key: "filter:review",  label: "Flag for Review" },
];

function formatDate(iso?: string) {
  if (!iso) return "";
  const d = new Date(iso);
  const now = new Date();
  if (d.toDateString() === now.toDateString())
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (d.getFullYear() === now.getFullYear())
    return d.toLocaleDateString([], { month: "short", day: "numeric" });
  return d.toLocaleDateString([], { month: "short", day: "numeric", year: "2-digit" });
}

function avatarBg(name: string) {
  const c = ["#1a73e8","#ea4335","#34a853","#fbbc04","#9c27b0","#e91e63","#00897b","#f4511e"];
  return c[(name || "?").charCodeAt(0) % c.length];
}

function filterEmails(emails: EmailSummary[], key: string) {
  if (!key || key === "all") return emails;
  if (key === "filter:action")  return emails.filter(e => e.action_required);
  if (key === "filter:unread")  return emails.filter(e => !e.is_read);
  if (key === "filter:review")  return emails.filter(e => e.needs_review);

  // "status" parent — show everything
  if (key === "status") return emails;

  // "s:SubStatus" — filter by sub_status
  if (key.startsWith("s:")) {
    const sub = key.slice(2);
    return emails.filter(e => e.sub_status === sub);
  }

  return emails;
}

function getListTitle(key: string, searchQuery: string) {
  if (searchQuery) return `Results for "${searchQuery}"`;
  const map: Record<string, string> = {
    all: "All Jobs",
    status: "By Status",
    "filter:action": "Needs Action",
    "filter:unread": "Unread",
    "filter:review": "Flagged for Review",
    "s:Interview":       "Interviews",
    "s:Offer":           "Offers",
    "s:Assessment":      "Assessments",
    "s:Action Required": "Action Required",
    "s:Waiting":         "Waiting",
    "s:Rejected":        "Rejected",
    "s:Needs Review":    "Needs Review",
  };
  return map[key] || key;
}

function Avatar({ name, email }: { name: string; email: string }) {
  const letter = (name || email || "?")[0].toUpperCase();
  return (
    <div className="avatar" style={{ background: avatarBg(name || email) }}>
      {letter}
    </div>
  );
}

function StatusBadge({ label }: { label: string }) {
  const cfg = STATUS_CFG[label] ?? STATUS_CFG["Waiting"];
  return (
    <span className="status-badge" style={{ background: cfg.bg, color: cfg.color }}>
      <span className="status-dot" style={{ background: cfg.dot }} />
      {label}
    </span>
  );
}

function ConfidencePip({ value }: { value: number }) {
  const color = value >= 0.9 ? "#34a853" : value >= 0.7 ? "#fbbc04" : "#ea4335";
  return (
    <span
      title={`Confidence: ${Math.round(value * 100)}%`}
      style={{
        display: "inline-block",
        width: 7, height: 7,
        borderRadius: "50%",
        background: color,
        marginLeft: 6,
        verticalAlign: "middle",
        flexShrink: 0,
      }}
    />
  );
}

function EmailRow({
  email, selected, onClick,
}: {
  email: EmailSummary; selected: boolean; onClick: (e: EmailSummary) => void;
}) {
  const cls = ["email-row", selected ? "selected" : "", !email.is_read ? "unread" : ""]
    .filter(Boolean).join(" ");
  return (
    <div className={cls} onClick={() => onClick(email)}>
      <Avatar name={email.sender} email={email.sender_email} />
      <div className="email-row-body">
        <div className="email-row-top">
          <span className="email-sender">{email.sender || email.sender_email}</span>
          <span className="email-date">{formatDate(email.date)}</span>
        </div>
        <div className="email-row-mid">
          <span className="email-subject">{email.subject}</span>
          {email.action_required && <span className="action-chip">Action needed</span>}
        </div>
        <div className="email-row-bot">
          <span className="email-snippet">{email.snippet}</span>
          <span style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
            <StatusBadge label={email.sub_status} />
            <ConfidencePip value={email.confidence} />
          </span>
        </div>
      </div>
    </div>
  );
}

function EmailDetailPanel({ email, onClose }: { email: EmailSummary; onClose: () => void }) {
  const [detail, setDetail] = useState<EmailDetail | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      try {
        const d = await apiFetch<EmailDetail>(`/emails/${email.id}`);
        if (active) setDetail(d);
      } catch {
        if (active) setDetail(email as EmailDetail);
      } finally {
        if (active) setLoading(false);
      }
    }
    void load();
    return () => { active = false; };
  }, [email]);

  const data = detail || email;
  return (
    <div className="detail-panel">
      <div className="detail-header">
        <button className="icon-btn" onClick={onClose}>←</button>
        <h2 className="detail-subject">{data.subject}</h2>
      </div>
      <div className="detail-meta-row">
        <Avatar name={data.sender} email={data.sender_email} />
        <div className="detail-meta-info">
          <div className="detail-from">
            <strong>{data.sender}</strong>
            <span className="detail-email"> {"<" + data.sender_email + ">"}</span>
          </div>
          <div className="detail-chips">
            <StatusBadge label={data.sub_status} />
            <ConfidencePip value={data.confidence} />
            {data.company && data.company !== "Unknown" && (
              <span className="meta-chip">{data.company}</span>
            )}
            {data.role && data.role !== "Unknown" && (
              <span className="meta-chip">{data.role}</span>
            )}
            {data.needs_review && (
              <span className="meta-chip" style={{ background: "#f3e8fd", color: "#7b1fa2" }}>
                Review needed
              </span>
            )}
          </div>
          {data.evidence_quote && (
            <div style={{
              marginTop: 6, padding: "6px 10px",
              background: "#f8f9fa", borderLeft: "3px solid #1a73e8",
              borderRadius: 4, fontSize: 12, color: "#3c4043",
              fontStyle: "italic", maxWidth: 480,
            }}>
              "{data.evidence_quote}"
            </div>
          )}
          <div className="detail-date">{new Date(data.date).toLocaleString()}</div>
        </div>
      </div>
      <div className="detail-body">
        {loading ? (
          <div className="spinner-sm" />
        ) : detail?.body_html ? (
          <iframe srcDoc={detail.body_html} sandbox="allow-same-origin" className="email-iframe" title="email-body" />
        ) : (
          <pre className="email-plain">{detail?.body_text || data.snippet}</pre>
        )}
      </div>
    </div>
  );
}

function Sidebar({
  activeKey, onSelect, stats, onLogout,
}: {
  activeKey: string; onSelect: (v: string) => void; stats: StatsSummary; onLogout: () => void;
}) {
  const jobSub = stats.job_sub || {};
  const [expanded, setExpanded] = useState<Set<string>>(new Set(["status"]));

  function toggle(key: string) {
    setExpanded(prev => {
      const next = new Set(prev);
      next.has(key) ? next.delete(key) : next.add(key);
      return next;
    });
  }

  function countFor(key: string) {
    if (key === "all")           return stats.total || 0;
    if (key === "filter:action") return stats.action_required || 0;
    if (key === "filter:unread") return stats.unread || 0;
    if (key === "filter:review") return stats.needs_review || 0;
    if (key === "status")        return stats.total || 0;
    if (key.startsWith("s:"))    return jobSub[key.slice(2)] || 0;
    return 0;
  }

  return (
    <aside className="sidebar">
      <nav className="sidebar-nav">
        <div className="nav-section">
          {SIDEBAR_TREE.map(item => {
            const parentActive = activeKey === item.key;
            const childActive  = activeKey.startsWith(item.key + ":");
            const isExpanded   = expanded.has(item.key);
            const count        = countFor(item.key);
            return (
              <div key={item.key}>
                <button
                  className={`nav-item${parentActive ? " nav-active" : ""}${childActive ? " nav-parent-child-active" : ""}`}
                  onClick={() => { if (item.subs) toggle(item.key); onSelect(item.key); }}
                >
                  <span className="nav-label">{item.label}</span>
                  {count > 0 && (
                    <span className={`nav-count${parentActive || childActive ? " nav-count-active" : ""}`}>
                      {count}
                    </span>
                  )}
                  {item.subs && <span className={`nav-chevron${isExpanded ? " open" : ""}`}>›</span>}
                </button>
                {item.subs && isExpanded && (
                  <div className="nav-sub-items">
                    {item.subs.map(sub => {
                      const subActive = activeKey === sub.key;
                      const subCount  = countFor(sub.key);
                      return (
                        <button
                          key={sub.key}
                          className={`nav-sub-item${subActive ? " nav-active" : ""}`}
                          onClick={() => onSelect(sub.key)}
                        >
                          <span className="nav-label">{sub.label}</span>
                          {subCount > 0 && (
                            <span className={`nav-count${subActive ? " nav-count-active" : ""}`}>
                              {subCount}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        <div className="nav-section">
          <div className="nav-section-title">Quick Filters</div>
          {QUICK_FILTERS.map(item => {
            const isActive = activeKey === item.key;
            const count    = countFor(item.key);
            return (
              <button
                key={item.key}
                className={`nav-item${isActive ? " nav-active" : ""}`}
                onClick={() => onSelect(item.key)}
              >
                <span className="nav-label">{item.label}</span>
                {count > 0 && (
                  <span className={`nav-count${isActive ? " nav-count-active" : ""}`}>{count}</span>
                )}
              </button>
            );
          })}
        </div>
      </nav>
      <div className="sidebar-divider" />
      <button className="logout-btn" onClick={onLogout}>Sign out</button>
    </aside>
  );
}

function SearchBar({ loading, onSearch }: { loading: boolean; onSearch: (v: string) => void }) {
  const [value, setValue] = useState("");
  const inputRef = useRef<HTMLInputElement | null>(null);

  function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (value.trim()) onSearch(value.trim());
  }
  function handleClear() {
    setValue(""); onSearch(""); inputRef.current?.focus();
  }

  return (
    <form className="search-bar-form" onSubmit={handleSubmit}>
      <div className="search-bar-inner">
        <span className="search-icon-label">AI</span>
        <input
          ref={inputRef}
          className="search-input"
          type="text"
          placeholder='Search — try "rejected this week", "microsoft interviews", "offers"'
          value={value}
          onChange={e => setValue(e.target.value)}
        />
        {value && (
          <button type="button" className="clear-btn" onClick={handleClear}>×</button>
        )}
        <button type="submit" className="search-submit-btn" disabled={loading}>
          {loading ? <span className="spinner-xs" /> : "Search"}
        </button>
      </div>
    </form>
  );
}

function LoadingScreen() {
  const [pct, setPct]   = useState(0);
  const [msg, setMsg]   = useState("Connecting to Gmail...");

  useEffect(() => {
    const phases = [
      { at: 800,   pct: 15, msg: "Fetching job emails..." },
      { at: 2500,  pct: 35, msg: "Grouping by thread..." },
      { at: 6000,  pct: 55, msg: "Running deterministic rules..." },
      { at: 11000, pct: 72, msg: "AI classifying ambiguous emails..." },
      { at: 18000, pct: 88, msg: "Building your job tracker..." },
      { at: 25000, pct: 94, msg: "Almost there..." },
    ];
    const tick   = window.setInterval(() => setPct(c => c < 96 ? c + 0.3 : c), 120);
    const timers = phases.map(p =>
      window.setTimeout(() => { setPct(c => Math.max(c, p.pct)); setMsg(p.msg); }, p.at)
    );
    return () => { window.clearInterval(tick); timers.forEach(clearTimeout); };
  }, []);

  return (
    <div className="loading-screen">
      <div className="loading-card">
        <img src={logoUrl} alt="MailMind" className="loading-logo" />
        <div className="loading-brand">
          <span className="mm-red">Mail</span><span className="mm-dark">Mind</span>
        </div>
        <p className="loading-msg">{msg}</p>
        <div className="loading-bar-track">
          <div className="loading-bar-fill" style={{ width: `${pct.toFixed(1)}%` }} />
        </div>
        <p className="loading-pct">{Math.round(pct)}%</p>
      </div>
    </div>
  );
}

function EmptyState({ query }: { query: string }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">📭</div>
      <p className="empty-title">No jobs found</p>
      <p className="empty-sub">
        {query ? `No results for "${query}"` : "No job emails in this category."}
      </p>
    </div>
  );
}

export default function DashboardPage() {
  const [user,          setUser]          = useState<AuthUser | null>(null);
  const [emails,        setEmails]        = useState<EmailSummary[]>([]);
  const [stats,         setStats]         = useState<StatsSummary>({});
  const [activeKey,     setActiveKey]     = useState("all");
  const [selectedEmail, setSelectedEmail] = useState<EmailSummary | null>(null);
  const [searchQuery,   setSearchQuery]   = useState("");
  const [loading,       setLoading]       = useState(true);
  const [searching,     setSearching]     = useState(false);
  const [error,         setError]         = useState("");

  useEffect(() => {
    document.body.classList.add("dashboard-page");
    return () => document.body.classList.remove("dashboard-page");
  }, []);

  async function loadEmails() {
    setLoading(true); setError("");
    try {
      const [er, sr] = await Promise.all([
        apiFetch<EmailsResponse>("/emails"),
        apiFetch<StatsSummary>("/emails/stats/summary"),
      ]);
      setEmails(er.emails || []);
      setStats(sr || {});
    } catch {
      setError("Could not load emails. Is the backend running on port 8000?");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    let active = true;
    async function boot() {
      try {
        const u = await apiFetch<AuthUser>("/auth/me");
        if (!active) return;
        setUser(u);
        await loadEmails();
      } catch {
        if (!active) return;
        setError("Not logged in. Redirecting...");
        window.setTimeout(() => { window.location.href = "/"; }, 2000);
      }
    }
    void boot();
    return () => { active = false; };
  }, []);

  async function handleSearch(query: string) {
    setSearchQuery(query);
    if (!query) { await loadEmails(); return; }
    setSearching(true);
    try {
      const data = await apiFetch<SearchResponse>("/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      setEmails(data.results || []);
      setActiveKey("all");
    } catch {
      setError("Search failed.");
    } finally {
      setSearching(false);
    }
  }

  async function handleLogout() {
    try { await apiFetch<{ message: string }>("/auth/logout", { method: "POST" }); }
    catch { /* ignore */ }
    finally { window.location.href = "/"; }
  }

  const visibleEmails = useMemo(() => filterEmails(emails, activeKey), [emails, activeKey]);
  const jobSub = stats.job_sub || {};

  if (loading && emails.length === 0) return <LoadingScreen />;

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="top-bar-left">
          <div className="topbar-brand">
            <img src={logoUrl} alt="MailMind" className="topbar-logo-img" />
            <div className="topbar-brand-name">
              <span className="mm-red">Mail</span><span className="mm-dark">Mind</span>
            </div>
          </div>
        </div>
        <div className="top-bar-right">
          {user && <Avatar name={user.email} email={user.email} />}
        </div>
      </header>

      <div className="body-row">
        <Sidebar
          activeKey={activeKey}
          onSelect={v => { setActiveKey(v); setSelectedEmail(null); }}
          stats={stats}
          onLogout={handleLogout}
        />

        <main className={`email-list-panel${selectedEmail ? " panel-shrink" : ""}`}>
          {error && <div className="error-bar">{error}</div>}

          <div className="stat-cards">
            <div className="stat-card">
              <div className="stat-num">{stats.total || 0}</div>
              <div className="stat-label">Total</div>
            </div>
            <div className="stat-card blue">
              <div className="stat-num">{jobSub.Interview || 0}</div>
              <div className="stat-label">Interviews</div>
            </div>
            <div className="stat-card green">
              <div className="stat-num">{jobSub.Offer || 0}</div>
              <div className="stat-label">Offers</div>
            </div>
            <div className="stat-card">
              <div className="stat-num">{jobSub.Rejected || 0}</div>
              <div className="stat-label">Rejected</div>
            </div>
            <div className="stat-card yellow">
              <div className="stat-num">{(jobSub["Needs Review"] || 0)}</div>
              <div className="stat-label">Needs Review</div>
            </div>
          </div>

          <div className="inline-search-wrap">
            <SearchBar onSearch={handleSearch} loading={searching} />
          </div>

          <div className="list-toolbar">
            <span className="list-title">{getListTitle(activeKey, searchQuery)}</span>
            <button className="refresh-btn" onClick={() => void loadEmails()} title="Refresh">↻</button>
          </div>

          {loading ? (
            <div className="full-center"><div className="spinner" /></div>
          ) : visibleEmails.length === 0 ? (
            <EmptyState query={searchQuery} />
          ) : (
            <div className="email-list">
              {visibleEmails.map(email => (
                <EmailRow
                  key={email.id}
                  email={email}
                  selected={selectedEmail?.id === email.id}
                  onClick={chosen => setSelectedEmail(selectedEmail?.id === chosen.id ? null : chosen)}
                />
              ))}
            </div>
          )}
        </main>

        {selectedEmail && (
          <EmailDetailPanel email={selectedEmail} onClose={() => setSelectedEmail(null)} />
        )}
      </div>
    </div>
  );
}
