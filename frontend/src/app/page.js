"use client";

import { useState } from 'react';
import styles from './page.module.css';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

export default function Home() {
  const [activeTab, setActiveTab] = useState('analyze');
  const [drugs, setDrugs] = useState('');
  const [symptoms, setSymptoms] = useState('');
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const [query, setQuery] = useState('');
  const [qaResult, setQaResult] = useState(null);
  const [qaLoading, setQaLoading] = useState(false);
  const [qaError, setQaError] = useState(null);

  const handleAnalyze = async () => {
    const drugList = drugs.split(/[\n,]/).map(d => d.trim()).filter(Boolean);
    if (drugList.length < 2) {
      setError('Please enter at least two medications separated by commas or new lines.');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/analyze`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          drugs: drugList,
          symptoms: symptoms.trim() || null,
        }),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || 'Analysis failed. Please check backend connection.');
      }

      const data = await response.json();
      setResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleAsk = async () => {
    if (!query.trim()) {
      setQaError('Please enter a clinical question.');
      return;
    }

    setQaLoading(true);
    setQaError(null);
    setQaResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/ask`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ query: query.trim() }),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || 'Query failed. Please check backend connection.');
      }

      const data = await response.json();
      setQaResult(data);
    } catch (err) {
      setQaError(err.message);
    } finally {
      setQaLoading(false);
    }
  };

  return (
    <main className={styles.main}>
      <div className={styles.container}>
        <div className={styles.hero}>
          <h1 className={styles.title}>PharmaVision AI</h1>
          <p className={styles.subtitle}>Graph-RAG Drug Interaction Intelligence Platform</p>
        </div>

        <div className={styles.tabs}>
          <button
            type="button"
            className={`${styles.tabButton} ${activeTab === 'analyze' ? styles.tabButtonActive : ''}`}
            onClick={() => setActiveTab('analyze')}
          >
            Interaction Check
          </button>
          <button
            type="button"
            className={`${styles.tabButton} ${activeTab === 'ask' ? styles.tabButtonActive : ''}`}
            onClick={() => setActiveTab('ask')}
          >
            Clinical Q&amp;A
          </button>
        </div>

        {activeTab === 'analyze' ? (
          <div className={styles.grid}>
            {/* Input Section */}
            <div className={styles.inputSection}>
              <label className={styles.label}>Medication List</label>
              <textarea
                className={styles.textarea}
                placeholder="e.g. Warfarin, Aspirin, Ibuprofen"
                rows={6}
                value={drugs}
                onChange={(e) => setDrugs(e.target.value)}
              />

              <label className={styles.label}>Symptoms (Optional)</label>
              <textarea
                className={styles.textarea}
                placeholder="e.g. Dizziness, Bleeding"
                rows={3}
                value={symptoms}
                onChange={(e) => setSymptoms(e.target.value)}
              />

              <button
                className={styles.button}
                onClick={handleAnalyze}
                disabled={loading}
              >
                {loading ? 'Analyzing...' : 'Analyze Risks'}
              </button>

              {error && (
                <div style={{ color: 'var(--danger)', marginTop: '1rem', textAlign: 'center' }}>
                  {error}
                </div>
              )}
            </div>

            {/* Results Section */}
            <div className={styles.resultsSection}>
              {!results && !loading && (
                <div className={styles.card} style={{ opacity: 0.65, textAlign: 'center' }}>
                  <h3>Enter at least two medications to begin analysis</h3>
                </div>
              )}

              {results?.primary_alert && (
                <InteractionCard
                  data={results.primary_alert}
                  isPrimary={true}
                  styles={styles}
                />
              )}

              {results?.other_interactions?.map((inter, idx) => (
                <InteractionCard
                  key={idx}
                  data={inter}
                  styles={styles}
                />
              ))}

              {results && !results.primary_alert && results.other_interactions.length === 0 && (
                <div className={styles.card}>
                  <h3 style={{ color: 'var(--success)' }}>No interactions found.</h3>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className={styles.grid}>
            <div className={styles.inputSection}>
              <label className={styles.label}>Clinical Question</label>
              <textarea
                className={styles.textarea}
                placeholder="e.g. What are the interactions between warfarin and amiodarone?"
                rows={5}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <button
                className={styles.button}
                onClick={handleAsk}
                disabled={qaLoading}
              >
                {qaLoading ? 'Searching...' : 'Ask AI'}
              </button>
              {qaError && (
                <div style={{ color: 'var(--danger)', marginTop: '1rem', textAlign: 'center' }}>
                  {qaError}
                </div>
              )}
            </div>

            <div className={styles.resultsSection}>
              {!qaResult && !qaLoading && (
                <div className={styles.card} style={{ opacity: 0.65, textAlign: 'center' }}>
                  <h3>Ask a question about drug interactions</h3>
                </div>
              )}
              {qaResult && (
                <div className={styles.card}>
                  <div className={styles.cardHeader}>
                    <div className={styles.drugNames}>Clinical Assistant Answer</div>
                  </div>
                  <div className={styles.explanation} style={{ whiteSpace: 'pre-wrap' }}>
                    {qaResult.answer}
                  </div>
                  {qaResult.sources?.length > 0 && (
                    <div style={{ marginTop: '1rem', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                      <strong>Sources ({qaResult.sources.length}):</strong>{' '}
                      {qaResult.sources.map((s, i) => `${s.source || 'unknown'}#${s.source_id || i}`).join(', ')}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </main>
  );
}

function InteractionCard({ data, isPrimary = false, styles }) {
  const getSeverityClass = (sev) => {
    const s = sev.toLowerCase();
    if (s.includes('major') || s.includes('contra')) return styles.severityMajor;
    if (s.includes('moderate')) return styles.severityModerate;
    if (s.includes('minor')) return styles.severityMinor;
    return styles.severityUnknown;
  };

  return (
    <div className={styles.card} style={isPrimary ? { border: '1px solid var(--danger)' } : {}}>
      <div className={styles.cardHeader}>
        <div className={styles.drugNames}>
          {data.drug1} + {data.drug2}
        </div>
        <div className={`${styles.severityTag} ${getSeverityClass(data.severity)}`}>
          {data.severity}
        </div>
      </div>

      <div className={styles.detailGrid}>
        <div className={styles.detailItem}>
          <h4>TYPE</h4>
          <p>{data.interaction_type}</p>
        </div>
        <div className={styles.detailItem}>
          <h4>MECHANISM</h4>
          <p>{data.mechanism || 'Unknown'}</p>
        </div>
        {data.score > 0 && (
          <div className={styles.detailItem}>
            <h4>RISK SCORE</h4>
            <p>{data.score}/5</p>
          </div>
        )}
      </div>

      {data.explanation && (
        <div className={styles.explanation}>
          <div style={{ marginBottom: '0.5rem', fontWeight: 600, color: isPrimary ? 'var(--danger)' : 'var(--text-main)' }}>
            AI Analysis:
          </div>
          {data.explanation}


          {data.clinical_effect && (
            <div style={{ marginTop: '0.8rem', paddingTop: '0.5rem', borderTop: '1px solid rgba(255,255,255,0.1)' }}>
              <strong style={{ color: 'var(--warning)' }}>Clinical Effect:</strong>
              <div style={{ marginTop: '0.2rem' }}>{data.clinical_effect}</div>
            </div>
          )}

          {data.estimated_duration && (
            <div style={{ marginTop: '0.8rem' }}>
              <strong style={{ color: '#aaa', fontSize: '0.9rem' }}>⏱ Estimated Duration:</strong>
              <span style={{ marginLeft: '0.5rem', fontSize: '0.95rem' }}>{data.estimated_duration}</span>
            </div>
          )}

          {data.recommendation && (
            <div style={{ marginTop: '0.8rem', padding: '0.5rem', background: 'rgba(0, 176, 155, 0.1)', borderRadius: '4px', borderLeft: '3px solid var(--success)' }}>
              <strong style={{ color: 'var(--success)' }}>Recommendation:</strong>
              <div style={{ marginTop: '0.2rem' }}>{data.recommendation}</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
