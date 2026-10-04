import type { Metadata } from "next";
import { Geist, Geist_Mono, Newsreader } from "next/font/google";
import "./globals.css";
import SiteHeader from "@/components/SiteHeader";
import { ThemeProvider } from "@/components/ThemeProvider";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
  display: "swap",
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
  display: "swap",
});

/*
 * Serif for anything that behaves like prose: page and paper titles, the topic
 * name, section headings, and pull quotes.
 *
 * Newsreader is variable, so `wght` covers the whole 200-800 range from one
 * file — the weight ramp stays continuous and the browser can also apply the
 * font's own `opsz` axis via `font-optical-sizing`, which is what keeps the
 * hairlines even as the type gets larger. Italic is a real cut rather than a
 * synthesised slant, which matters because quoted passages lean on it.
 */
const newsreader = Newsreader({
  variable: "--font-newsreader",
  subsets: ["latin"],
  style: ["normal", "italic"],
  display: "swap",
});

export const metadata: Metadata = {
  title: {
    default: "Research Agent",
    template: "%s · Research Agent",
  },
  description:
    "Explore a research topic as a structured landscape: key papers, themes, timeline, relationships, and a reading path.",
};

/*
 * Runs before first paint so a dark-mode reader never gets a flash of the light
 * theme. Kept inline and dependency-free on purpose — an external script here
 * would be too late to prevent the flash it is meant to avoid.
 */
const THEME_INIT = `(function(){try{var t=localStorage.getItem("research-agent-theme");var d=t?t==="dark":window.matchMedia("(prefers-color-scheme: dark)").matches;document.documentElement.classList.toggle("dark",d);}catch(e){}})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${geistSans.variable} ${geistMono.variable} ${newsreader.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT }} />
      </head>
      <body className="flex min-h-full flex-col bg-app-bg text-app-ink">
        <ThemeProvider>
          <a
            href="#main"
            className="focus-ring sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded-sm focus:bg-app-surface focus:px-3 focus:py-2 focus:text-body focus:text-app-heading"
          >
            Skip to content
          </a>
          <SiteHeader />
          <main id="main" className="flex-1">
            {children}
          </main>
        </ThemeProvider>
      </body>
    </html>
  );
}