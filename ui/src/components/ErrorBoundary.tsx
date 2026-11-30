/**
 * Catches a render error inside one tab so the rest of the app keeps working
 * (without it React unmounts everything: a white screen). Shows the error and
 * a "try again" button that re-mounts the tab.
 */
import { Component, type ReactNode } from 'react'

interface Props {
  name: string
  children: ReactNode
}

export class ErrorBoundary extends Component<Props, { error: Error | null }> {
  state = { error: null as Error | null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    console.error(`[${this.props.name}] render error`, error)
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return (
      <div className="panel" style={{ margin: 16, padding: 14, fontSize: 11, lineHeight: 1.6 }}>
        <b>The {this.props.name} tab hit an error and stopped drawing.</b>
        <pre style={{ whiteSpace: 'pre-wrap', color: 'var(--h-bad)', margin: '8px 0' }}>{error.message}</pre>
        <button className="btn" onClick={() => this.setState({ error: null })}>
          try again
        </button>{' '}
        <span className="dim">The browser console (F12) has the full trace; please send it if this repeats.</span>
      </div>
    )
  }
}
