import type { Metadata } from "next";
import { Geist, Geist_Mono, Noto_Nastaliq_Urdu } from "next/font/google";
import AppHeader from "@/components/shell/AppHeader";
import QueryProvider from "@/components/providers/QueryProvider";
import "./globals.css";

const geist = Geist({
  subsets: ["latin"],
  variable: "--font-geist",
  display: "swap",
});

const geistMono = Geist_Mono({
  subsets: ["latin"],
  variable: "--font-geist-mono",
  display: "swap",
});

const nastaliq = Noto_Nastaliq_Urdu({
  subsets: ["arabic"],
  weight: ["400", "700"],
  variable: "--font-nastaliq",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Miras-AI",
  description: "Clerk audit desk for restored Urdu land registers",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${geist.variable} ${geistMono.variable} ${nastaliq.variable} antialiased`}>
        <QueryProvider>
          <AppHeader />
          <main className="mx-auto max-w-[1440px] px-4 py-6 md:px-6">{children}</main>
        </QueryProvider>
      </body>
    </html>
  );
}
