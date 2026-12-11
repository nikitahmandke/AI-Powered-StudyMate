import React, { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  Award,
  BarChart3,
  BookOpen,
  CalendarClock,
  ChevronDown,
  ChevronRight,
  Cpu,
  FileText,
  FlaskConical,
  HelpCircle,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquareText,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { useAuth } from "../context/AuthContext";

const STUDENT_NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/materials", label: "Material Library", icon: FileText },
  { to: "/syllabus", label: "Syllabus Mapping", icon: BookOpen },
  { to: "/planner", label: "Study Planner", icon: CalendarClock },
  { to: "/quizzes", label: "Quizzes", icon: HelpCircle },
  { to: "/revision", label: "Smart Revision", icon: Layers },
  { to: "/chat", label: "AI Study Assistant", icon: MessageSquareText },
  { to: "/progress", label: "Progress Analytics", icon: BarChart3 },
];

const RESEARCH_NAV_ITEMS = [
  { to: "/agents", label: "Agent Activity", icon: Activity },
  { to: "/models", label: "Model Performance", icon: Cpu },
];

export default function Layout() {
  const { user, logout } = useAuth();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [researchOpen, setResearchOpen] = useState(false);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);

  useEffect(() => {
    api
      .health()
      .then((h) => setBackendOk(h.status === "ok"))
      .catch(() => setBackendOk(false));
  }, []);

  const SidebarContent = () => (
    <div className="flex h-full flex-col justify-between bg-slate-900 text-slate-100">
      <div>
        <div className="flex items-center gap-2.5 border-b border-slate-800 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-indigo-500 font-bold text-white shadow">
            <Award className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-bold tracking-tight text-white">StudyMate AI</p>
            <p className="text-[11px] text-slate-400">Agentic Academic Workspace</p>
          </div>
        </div>

        <nav className="mt-4 space-y-1 px-3">
          {STUDENT_NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-indigo-600 text-white shadow-sm"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}

          {/* Collapsible Advanced / Research Section (collapsed by default) */}
          <div className="pt-4">
            <button
              type="button"
              onClick={() => setResearchOpen((o) => !o)}
              aria-expanded={researchOpen}
              className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-xs font-semibold uppercase tracking-wider text-slate-400 transition-colors hover:bg-slate-800/70 hover:text-slate-200"
            >
              <span className="inline-flex items-center gap-2">
                <FlaskConical className="h-3.5 w-3.5" />
                Advanced / Research
              </span>
              {researchOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
            </button>

            {researchOpen && (
              <div className="mt-1 space-y-1 pl-2">
                {RESEARCH_NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      onClick={() => setSidebarOpen(false)}
                      className={({ isActive }) =>
                        `flex items-center gap-3 rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                          isActive
                            ? "bg-indigo-600 text-white shadow-sm"
                            : "text-slate-400 hover:bg-slate-800 hover:text-white"
                        }`
                      }
                    >
                      <Icon className="h-3.5 w-3.5 shrink-0" />
                      <span>{item.label}</span>
                    </NavLink>
                  );
                })}
              </div>
            )}
          </div>
        </nav>
      </div>

      <div className="border-t border-slate-800 p-4">
        <div className="mb-3 flex items-center justify-between rounded-md bg-slate-800/70 px-3 py-2 text-xs">
          <span className="text-slate-400">Local Engine</span>
          <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
            <span
              className={`h-2 w-2 rounded-full ${
                backendOk === true ? "bg-emerald-400" : backendOk === false ? "bg-rose-400" : "bg-amber-400"
              }`}
            />
            {backendOk === true ? "Online" : backendOk === false ? "Offline" : "Checking"}
          </span>
        </div>
        <div className="mb-3 truncate px-1">
          <p className="truncate text-xs font-semibold text-white">{user?.full_name}</p>
          <p className="truncate text-[11px] text-slate-400">{user?.email}</p>
        </div>
        <button
          onClick={() => void logout()}
          className="flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
        >
          <LogOut className="h-3.5 w-3.5" />
          Sign Out
        </button>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen overflow-x-hidden bg-slate-50">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block">
        <div className="sticky top-0 h-screen">
          <SidebarContent />
        </div>
      </aside>

      {/* Mobile Drawer */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-900/60" onClick={() => setSidebarOpen(false)} />
          <div className="relative z-10 w-64 max-w-[80vw]">
            <button
              aria-label="Close menu"
              onClick={() => setSidebarOpen(false)}
              className="absolute right-3 top-3 rounded-md p-1 text-slate-300 hover:bg-slate-800"
            >
              <X className="h-5 w-5" />
            </button>
            <SidebarContent />
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-3 backdrop-blur lg:hidden">
          <button
            aria-label="Open navigation menu"
            onClick={() => setSidebarOpen(true)}
            className="rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-100"
          >
            <Menu className="h-5 w-5" />
          </button>
          <span className="text-sm font-bold text-slate-900">AI-Powered StudyMate</span>
          <div className="w-9" />
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
