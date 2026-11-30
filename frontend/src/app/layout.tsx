import type { Metadata } from "next";
import { Noto_Nastaliq_Urdu, Source_Sans_3 } from "next/font/google";
import "./globals.css";

const sourceSans = Source_Sans_3({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const nastaliq = Noto_Nastaliq_Urdu({
  subsets: ["arabic"],
  weight: ["400", "700"],
  variable: "--font-urdu",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Miras-AI — Clerk Audit Dashboard",
  description: "Legacy land record recovery with amber-flagged human sign-off",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${sourceSans.variable} ${nastaliq.variable} antialiased`}>
        <header className="border-b border-[var(--line)] bg-[var(--panel)]/90 backdrop-blur">
          <div className="mx-auto flex max-w-7xl items-baseline justify-between gap-4 px-4 py-4 sm:px-6">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.18em] text-[var(--muted)]">
                Revenue clerk console
              </p>
              <h1 className="text-2xl font-semibold tracking-tight text-[var(--ink)]">Miras-AI</h1>
            </div>
            <p className="hidden text-sm text-[var(--muted)] sm:block">
              Zero silent hallucination · amber = AI-reconstructed
            </p>
          </div>
        </header>
        <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">{children}</main>
      </body>
    </html>
  );
}
