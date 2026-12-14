"use client";

import { MagnifyingGlass } from "@phosphor-icons/react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { FormEvent, useEffect, useRef, useState } from "react";
import { DEFAULT_CLERK } from "@/lib/api";
import { useHotkeys } from "@/lib/hotkeys";
import { useReviewStore } from "@/lib/store";

export default function AppHeader() {
  const pathname = usePathname();
  const router = useRouter();
  const searchRef = useRef<HTMLInputElement>(null);

  // "Review" goes back to the page the clerk last worked on (kept in localStorage), else to Records to pick one.
  // Read after mount: the server render has no localStorage, and a different href would break hydration.
  const lastPageId = useReviewStore((s) => s.pageId);
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const reviewHref = mounted && lastPageId ? `/review/${lastPageId}` : "/records";

  const NAV = [
    { href: "/intake", label: "Intake" },
    { href: reviewHref, label: "Review" },
    { href: "/records", label: "Records" },
  ];

  useHotkeys({
    "/": (e) => {
      e.preventDefault();
      searchRef.current?.focus();
    },
  });

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "/" && !(e.target instanceof HTMLInputElement)) {
        // handled by useHotkeys
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  function onSearch(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const q = new FormData(e.currentTarget).get("q")?.toString() ?? "";
    router.push(q ? `/records?q=${encodeURIComponent(q)}` : "/records");
  }

  return (
    <header className="sticky top-0 z-40 flex h-14 items-center gap-4 border-b border-line bg-surface px-4">
      <Link href="/intake" className="flex items-center gap-2.5 shrink-0">
        <span className="flex h-[22px] w-[22px] items-center justify-center rounded-[5px] bg-fg text-[10px] font-semibold text-white">
          M
        </span>
        <span className="text-[15px] font-semibold tracking-tight">Miras</span>
      </Link>

      <nav className="flex items-center gap-1">
        {NAV.map((item) => {
          const active =
            item.label === "Review"
              ? pathname.startsWith("/review")
              : pathname.startsWith(item.href);
          return (
            <Link
              key={item.label}
              href={item.href}
              className={[
                "rounded-[8px] px-3 py-2 text-sm transition-soft",
                active ? "bg-surface-muted font-medium text-fg" : "text-muted hover:text-fg",
              ].join(" ")}
            >
              {item.label}
            </Link>
          );
        })}
      </nav>

      <form onSubmit={onSearch} className="relative ml-auto hidden w-[280px] md:block">
        <MagnifyingGlass
          size={16}
          weight="regular"
          className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted"
        />
        <input
          ref={searchRef}
          name="q"
          placeholder="Search owner, khasra, mauza"
          className="h-10 w-full rounded-[8px] border border-line bg-bg pr-10 pl-9 text-sm placeholder:text-muted"
        />
        <kbd className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 rounded border border-line bg-surface px-1.5 text-[11px] text-muted tabular">
          /
        </kbd>
      </form>

      {/* No login yet: only the demo build has a clerk to show. The real clerk types their name at sign-off. */}
      {DEFAULT_CLERK.initials ? (
        <div
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-line bg-surface-muted text-xs font-semibold"
          title={DEFAULT_CLERK.name}
          aria-label={DEFAULT_CLERK.name}
        >
          {DEFAULT_CLERK.initials}
        </div>
      ) : null}
    </header>
  );
}
