/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        canvas: 'var(--bg-canvas)',
        surface: 'var(--bg-surface)',
        elevated: 'var(--bg-elevated)',
        line: 'var(--border-subtle)',
        ink: 'var(--text-primary)',
        muted: 'var(--text-secondary)',
        brand: {
          DEFAULT: 'var(--brand-primary)',
          hover: 'var(--brand-primary-hover)',
          accent: 'var(--brand-accent)',
        },
        risk: {
          low: 'var(--risk-low)',
          medium: 'var(--risk-medium)',
          high: 'var(--risk-high)',
          critical: 'var(--risk-critical)',
        },
      },
      boxShadow: {
        card: '0 1px 2px 0 rgba(0,0,0,0.05), 0 0 0 1px var(--border-subtle)',
        glow: '0 0 40px -12px rgba(59,130,246,0.35)',
      },
    },
  },
  plugins: [],
};
