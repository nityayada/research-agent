import Link from "next/link";
import ThemeToggle from "./ThemeToggle";

export default function SiteHeader() {
  return (
    <header className="sticky top-0 z-40 border-b border-app-border bg-app-bg">
      <div className="mx-auto flex h-14 w-full max-w-app-shell items-center justify-between gap-4 px-5 sm:px-8">
        <Link href="/" className="focus-ring group rounded-xs">
          <span className="font-serif text-body text-app-heading">
            Research Agent
          </span>
        </Link>
        <nav className="flex items-center gap-1">
          <Link
            href="/"
            className="focus-ring rounded-xs px-2.5 py-1.5 text-small text-app-muted transition-colors hover:text-app-heading"
          >
            New topic
          </Link>
          <ThemeToggle />
        </nav>
      </div>
    </header>
  );
}