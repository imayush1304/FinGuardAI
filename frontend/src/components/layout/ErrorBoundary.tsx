import React, { Component, ErrorInfo } from 'react';
import { AlertOctagon } from 'lucide-react';
import { Button } from '../ui';

export class ErrorBoundary extends Component<{ children: React.ReactNode }, { hasError: boolean; message: string }> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error) {
    return { hasError: true, message: error.message };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('FinGuard UI ErrorBoundary:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-canvas p-6">
          <div className="max-w-md w-full rounded-xl bg-surface border border-line p-6 text-center space-y-4">
            <AlertOctagon className="w-10 h-10 text-risk-critical mx-auto" />
            <h2 className="text-lg font-semibold text-ink">Something went wrong</h2>
            <p className="text-xs text-muted font-mono">{this.state.message}</p>
            <Button onClick={() => window.location.reload()}>Reload Dashboard</Button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
