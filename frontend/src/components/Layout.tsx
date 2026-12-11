import React, { useEffect, useRef, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Award,
  BarChart3,
  BookOpen,
  CalendarClock,
  ChevronDown,
  FileText,
  HelpCircle,
  Layers,
  LayoutDashboard,
  LogOut,
  Menu,
  MessageSquareText,
  User as UserIcon,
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

export default function Layout() {
  const { user, logout } = useAuth();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [backendOk, setBackendOk] = useState<boolean | null>(null);
  const profileContainerRef = useRef<HTMLDivElement | null>(null);
  const profileButtonRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    api
      .health()
      .then((h) => setBackendOk(h.status === "ok"))
      .catch(() => setBackendOk(false));
  }, []);

  useEffect(() => {
    if (!profileMenuOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (profileContainerRef.current && !profileContainerRef.current.contains(e.target as Node)) {
        setProfileMenuOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setProfileMenuOpen(false);
        profileButtonRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", handleOutside);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutside);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [profileMenuOpen]);

  const userInitials = (user?.full_name || "Student")
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() ?? "")
    .join("");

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
        </nav>
      </div>

      <div className="border-t border-slate-800 p-4">
        <div className="flex items-center justify-between rounded-md bg-slate-800/70 px-3 py-2 text-xs">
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
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white/95 px-4 py-2.5 backdrop-blur sm:px-6 lg:px-8">
          <div className="flex items-center gap-3">
            <button
              aria-label="Open navigation menu"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <span className="text-sm font-bold text-slate-900 lg:hidden">AI-Powered StudyMate</span>
            <span className="hidden text-xs font-medium text-slate-500 lg:inline">
              AI-Powered StudyMate Workspace
            </span>
          </div>

          <div ref={profileContainerRef} className="relative">
            <button
              ref={profileButtonRef}
              type="button"
              aria-haspopup="menu"
              aria-expanded={profileMenuOpen}
              aria-label="Account profile menu"
              onClick={() => setProfileMenuOpen((open) => !open)}
              className="inline-flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-left text-xs font-semibold text-slate-800 shadow-sm transition hover:bg-slate-50 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            >
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-100 text-[11px] font-bold text-indigo-700">
                {userInitials || <UserIcon className="h-3.5 w-3.5" />}
              </span>
              <span className="max-w-[140px] truncate">{user?.full_name || "Student"}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-500 transition-transform ${profileMenuOpen ? "rotate-180" : ""}`}
              />
            </button>

            {profileMenuOpen && (
              <div
                role="menu"
                aria-label="User profile options"
                className="absolute right-0 mt-1.5 w-56 origin-top-right rounded-xl border border-slate-200 bg-white py-1 shadow-lg ring-1 ring-black/5 focus:outline-none"
              >
                <div className="border-b border-slate-100 px-3.5 py-2.5">
                  <p className="truncate text-xs font-semibold text-slate-900">{user?.full_name || "Student"}</p>
                  {user?.email && <p className="truncate text-[11px] text-slate-500">{user.email}</p>}
                </div>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setProfileMenuOpen(false);
                    void logout();
                  }}
                  className="flex w-full items-center gap-2 px-3.5 py-2 text-left text-xs font-semibold text-rose-700 transition hover:bg-rose-50 focus:bg-rose-50 focus:outline-none"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  Logout
                </button>
              </div>
            )}
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6 lg:p-8">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
