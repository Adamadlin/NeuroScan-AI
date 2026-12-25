import { useState, useEffect, useCallback } from 'react'
import './index.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [file, setFile] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [status, setStatus] = useState('checking')

  const checkHealth = useCallback(async (signal) => {
    setStatus('checking')

    try {
      const response = await fetch(`${API_URL}/health`, {
        signal
      })

      if (!response.ok) {
        throw new Error('Server unavailable')
      }

      const data = await response.json()

      setStatus(data.status === 'ok' ? 'connected' : 'offline')

    } catch (err) {
      if (err.name !== 'AbortError') {
        setStatus('offline')
      }
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()

    checkHealth(controller.signal)

    return () => controller.abort()
  }, [checkHealth])

  function handleFile(event) {
    const selected = event.target.files?.[0]

    setResult(null)
    setError('')
    setFile(null)

    if (!selected) return

    if (!/\.tiff?$/i.test(selected.name)) {
      setError('Please select a TIFF image.')
      return
    }

    if (selected.size > 5 * 1024 * 1024) {
      setError('Image must be smaller than 5 MB.')
      return
    }

    setFile(selected)
  }

  async function handlePredict(event) {
    event.preventDefault()

    if (!file || loading) return

    setLoading(true)
    setError('')
    setResult(null)

    const formData = new FormData()
    formData.append('file', file)

    const start = performance.now()

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData
      })

      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : 'Inference request failed'
        )
      }

      setResult({
        ...data,
        roundTrip: performance.now() - start
      })

    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const panels = [
    { title: 'Original MRI', key: 'original' },
    { title: 'Segmentation Mask', key: 'mask' },
    { title: 'AI Overlay', key: 'overlay' }
  ]

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">NS</div>

          <div>
            <h1>NeuroScan AI</h1>
            <p>Edge AI Imaging Research</p>
          </div>
        </div>

        <div className="connection">
          <span className={`status-dot ${status}`} />

          {status === 'connected'
            ? 'Jetson Connected'
            : status === 'checking'
            ? 'Connecting...'
            : 'Jetson Offline'}

          <button
            className="secondary-button"
            onClick={() => checkHealth()}
          >
            Refresh
          </button>
        </div>
      </header>

      <main className="container">
        <div className="page-heading">
          <h2>MRI Segmentation Workspace</h2>
          <p>
            Run a trained U-Net locally on NVIDIA edge hardware.
          </p>
        </div>

        <div className="notice">
          Research prototype — not for medical diagnosis.
          Use compatible research dataset images only.
        </div>

        <section className="top-grid">
          <form className="panel upload" onSubmit={handlePredict}>
            <h3>Upload MRI</h3>

            <label htmlFor="mri-file">
              Select a compatible 256 × 256 TIFF image
            </label>

            <input
              id="mri-file"
              type="file"
              accept=".tif,.tiff,image/tiff"
              onChange={handleFile}
              disabled={loading}
            />

            {file && (
              <div className="file-info">
                {file.name}
                <span>
                  {(file.size / 1024).toFixed(1)} KB
                </span>
              </div>
            )}

            {error && (
              <div className="error" role="alert">
                {error}
              </div>
            )}

            <button
              className="primary-button"
              disabled={!file || loading || status !== 'connected'}
              type="submit"
            >
              {loading ? 'Running inference...' : 'Run Segmentation'}
            </button>
          </form>

          <section className="panel model-info">
            <h3>Inference Configuration</h3>

            <dl>
              <div>
                <dt>Architecture</dt>
                <dd>Custom U-Net</dd>
              </div>

              <div>
                <dt>Hardware</dt>
                <dd>Jetson Orin Nano 8GB</dd>
              </div>

              <div>
                <dt>Engine</dt>
                <dd>TensorRT 10.3 · FP16 enabled</dd>
              </div>

              <div>
                <dt>Parameters</dt>
                <dd>1,927,009</dd>
              </div>

              <div>
                <dt>Engine size</dt>
                <dd>4.09 MiB</dd>
              </div>
            </dl>
          </section>
        </section>

        <section className="results">
          <div className="section-heading">
            <h3>Segmentation Results</h3>

            {result && (
              <a
                className="secondary-button"
                href={result.overlay}
                download="neuroscan_overlay.png"
              >
                Download Overlay
              </a>
            )}
          </div>

          <div className="image-grid">
            {panels.map((panel) => (
              <article className="image-panel" key={panel.key}>
                <h4>{panel.title}</h4>

                <div className="image-frame">
                  {result ? (
                    <img
                      src={result[panel.key]}
                      alt={panel.title}
                    />
                  ) : (
                    <div className="placeholder">
                      {loading ? 'Processing...' : 'Awaiting MRI'}
                    </div>
                  )}
                </div>
              </article>
            ))}
          </div>
        </section>

        {result && (
          <section className="metrics">
            <div className="metric">
              <span>Inference Runtime</span>
              <strong>{result.inference_ms.toFixed(2)} ms</strong>
            </div>

            <div className="metric">
              <span>API Round Trip</span>
              <strong>{result.roundTrip.toFixed(1)} ms</strong>
            </div>

            <div className="metric">
              <span>Foreground Pixels</span>
              <strong>{result.foreground_pixels.toLocaleString()}</strong>
            </div>

            <div className="metric">
              <span>Decision Threshold</span>
              <strong>{result.threshold}</strong>
            </div>
          </section>
        )}

        <section className="panel evaluation">
          <h3>Model Evaluation</h3>

          <div className="evaluation-values">
            <div>
              <span>Validation Dice</span>
              <strong>0.7905</strong>
            </div>

            <div>
              <span>Held-out Test Dice</span>
              <strong>0.3719</strong>
            </div>

            <div>
              <span>TensorRT Benchmark</span>
              <strong>4.52 ms</strong>
            </div>
          </div>

          <p>
            The independent test revealed limited generalization.
            The TensorRT benchmark used synthetic input tensors
            and excludes API and image processing overhead.
          </p>
        </section>

        <footer>
          NeuroScan AI · Adam Adlin · Research Prototype
        </footer>
      </main>
    </div>
  )
}

export default App