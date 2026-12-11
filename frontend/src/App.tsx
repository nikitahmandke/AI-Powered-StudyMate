import React, { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Loader2 } from "lucide-react";
import Layout from "./components/Layout";
import { AuthProvider, useAuth } from "./context/AuthContext";
import AuthPage from "./pages/AuthPage";

const DashboardPage = lazy(() => import("./pages/DashboardPage"));
const MaterialsPage = lazy(() => import("./pages/MaterialsPage"));
const SyllabusPage = lazy(() => import("./pages/SyllabusPage"));
const PlannerPage = lazy(() => import("./pages/PlannerPage"));
const QuizzesPage = lazy(() => import("./pages/QuizzesPage"));
const SmartRevisionPage = lazy(() => import("./pages/SmartRevisionPage"));
const RagChatPage = lazy(() => import("./pages/RagChatPage"));
const ProgressPage = lazy(() => import("./pages/ProgressPage"));
const AgentsPage = lazy(() => import("./pages/AgentsPage"));
const ModelsPage = lazy(() => import("./pages/ModelsPage"));

function PageLoader() {
  return (
    <div className="flex h-64 items-center justify-center text-xs text-slate-500">
      <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" />
      Loading view...
    </div>
  );
}

function ProtectedRoute({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-sm text-slate-600">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-indigo-600" />
        Restoring StudyMate session...
      </div>
    );
  }
  if (!user) {
    return <Navigate to="/auth" replace />;
  }
  return <>{children}</>;
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Suspense fallback={<PageLoader />}>
          <Routes>
            <Route path="/auth" element={<AuthPage />} />
            <Route
              path="/"
              element={
                <ProtectedRoute>
                  <Layout />
                </ProtectedRoute>
              }
            >
              <Route index element={<DashboardPage />} />
              <Route path="materials" element={<MaterialsPage />} />
              <Route path="syllabus" element={<SyllabusPage />} />
              <Route path="planner" element={<PlannerPage />} />
              <Route path="quizzes" element={<QuizzesPage />} />
              <Route path="revision" element={<SmartRevisionPage />} />
              <Route path="flashcards" element={<Navigate to="/revision" replace />} />
              <Route path="chat" element={<RagChatPage />} />
              <Route path="progress" element={<ProgressPage />} />
              <Route path="agents" element={<AgentsPage />} />
              <Route path="models" element={<ModelsPage />} />
            </Route>
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </BrowserRouter>
    </AuthProvider>
  );
}
