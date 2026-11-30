/**
 * Catches a render error inside one tab so the rest of the app keeps working
 * (without it React unmounts everything: a white screen). Shows the error and
 * a "try again" button that re-mounts the tab.
 */
import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  name: string
  children: ReactNode
}

interface State {
  error: Error | null
  where: string
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null, where: '' }

  static getDerivedStateFromError(error: Error) {
    return { error, where: '' }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`[${this.props.name}] render error`, error, info.componentStack)
    // The innermost components and the top stack frames say *where* it broke.
    const comps = (info.componentStack ?? '').split('\n').map((l) => l.trim()).filter(Boolean).slice(0, 4)
    const frames = (error.stack ?? '').split('\n').slice(1, 4).map((l) => l.trim())
    this.setState({ where: [...comps, '--', ...frames].join('\n') })
  }

  render() {
    const { error, where } = this.state
    if (!error) return this.props.children
    return (
      <div className="panel" style={{ margin: 16, padding: 14, fontSize: 11, lineHeight: 1.6 }}>
        <b>The {this.props.name} tab hit an error and stopped drawing.</b>
        <pre style={{ whiteSpace: 'pre-wrap', color: 'var(--h-bad)', margin: '8px 0' }}>{error.message}</pre>
        {where && <pre style={{ whiteSpace: 'pre-wrap', fontSize: 10, margin: '0 0 8px' }} className="dim">{where}</pre>}
        <button className="btn" onClick={() => this.setState({ error: null, where: '' })}>
          try again
        </button>{' '}
        <span className="dim">The browser console (F12) has the full trace; please send it (or a screenshot of this box) if this repeats.</span>
      </div>
    )
  }
}
