import Link from "next/link";
import ThemeToggle from "./ThemeToggle";

export default function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-app-border bg-app-bg/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
        <Link href="/" className="group flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-app-accent text-white shadow-sm">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="h-4.5 w-4.5" aria-hidden>
              <path d="M4 19V4.5A1.5 1.5 0 0 1 5.5 3h11A1.5 1.5 0 0 1 18 4.5V19" strokeLinecap="round" strokeLinejoin="round" />
              <path d="M4 19c0 1.1.9 2 2 2h13" strokeLinecap="round" />
              <path d="m9 8 2 2 4-4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </span>
          <span className="text-base font-semibold tracking-tight text-app-heading">
            Research Agent
          </span>
        </Link>
        <nav className="flex items-center gap-3">
          <Link
            href="/"
            className="hidden text-sm text-app-muted transition-colors hover:text-app-accent sm:inline"
          >
            New topic
          </Link>
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}