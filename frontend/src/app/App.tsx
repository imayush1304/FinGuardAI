import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { useSelector } from 'react-redux';
import { RootState } from '../store';
import { AppShell } from '../components/layout/AppShell';
import { LandingPage } from '../features/landing/LandingPage';
import { ForgotPasswordPage, LoginPage, RegisterPage, ResetPasswordPage } from '../features/auth/AuthPages';

// Code-split authenticated dashboard pages for optimal bundle performance
const DashboardPage = lazy(() => import('../features/dashboard/DashboardPage').then((m) => ({ default: m.DashboardPage })));
const TransactionsPage = lazy(() => import('../features/transactions/TransactionsPage').then((m) => ({ default: m.TransactionsPage })));
const FraudDetectionPage = lazy(() => import('../features/fraud/FraudDetectionPage').then((m) => ({ default: m.FraudDetectionPage })));
const ComplaintsPage = lazy(() => import('../features/complaints/ComplaintsPage').then((m) => ({ default: m.ComplaintsPage })));
const AssistantPage = lazy(() => import('../features/assistant/AssistantPage').then((m) => ({ default: m.AssistantPage })));
const InvestigationsPage = lazy(() => import('../features/investigations/InvestigationsPage').then((m) => ({ default: m.InvestigationsPage })));
const EvaluationPage = lazy(() => import('../features/evaluation/EvaluationPage').then((m) => ({ default: m.EvaluationPage })));
const DocumentsPage = lazy(() => import('../features/documents/DocumentsPage').then((m) => ({ default: m.DocumentsPage })));
const SettingsPage = lazy(() => import('../features/settings/SettingsPage').then((m) => ({ default: m.SettingsPage })));

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const token = useSelector((s: RootState) => s.auth.accessToken);
  if (!token) return <Navigate to="/login" replace />;
  return <>{children}</>;
}

const PageLoader = () => (
  <div className="p-8 text-center text-xs text-muted animate-pulse">Loading module...</div>
);

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/register" element={<RegisterPage />} />
        <Route path="/forgot-password" element={<ForgotPasswordPage />} />
        <Route path="/reset-password" element={<ResetPasswordPage />} />

        <Route
          element={
            <ProtectedRoute>
              <AppShell />
            </ProtectedRoute>
          }
        >
          <Route path="/dashboard" element={<Suspense fallback={<PageLoader />}><DashboardPage /></Suspense>} />
          <Route path="/transactions" element={<Suspense fallback={<PageLoader />}><TransactionsPage /></Suspense>} />
          <Route path="/fraud" element={<Suspense fallback={<PageLoader />}><FraudDetectionPage /></Suspense>} />
          <Route path="/complaints" element={<Suspense fallback={<PageLoader />}><ComplaintsPage /></Suspense>} />
          <Route path="/assistant" element={<Suspense fallback={<PageLoader />}><AssistantPage /></Suspense>} />
          <Route path="/investigations" element={<Suspense fallback={<PageLoader />}><InvestigationsPage /></Suspense>} />
          <Route path="/evaluation" element={<Suspense fallback={<PageLoader />}><EvaluationPage /></Suspense>} />
          <Route path="/documents" element={<Suspense fallback={<PageLoader />}><DocumentsPage /></Suspense>} />
          <Route path="/settings" element={<Suspense fallback={<PageLoader />}><SettingsPage /></Suspense>} />
        </Route>

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
